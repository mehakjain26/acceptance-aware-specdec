"""SpecScheduler: one vLLM scheduler for profiling, static tables, and the
acceptance-aware controller.

It subclasses vLLM's default scheduler (AsyncScheduler) and, before each
scheduling step, writes vLLM's dynamic speculative-decoding lookup
(batch size -> draft length K). Step 3 confirmed vLLM honors this lookup
mid-run for K = 0..5.

Modes (environment variable SPEC_MODE):
  fixed       every batch size uses K = SPEC_K                (profiling, fixed-K baseline)
  table       a static table, SPEC_TABLE = path to JSON [[first_batch, last_batch, K], ...]
  pattern     test mode: cycle through fixed K values regardless of batch size,
              SPEC_PATTERN = "K:steps,K:steps,..." e.g. "2:15,4:15" (used to test
              which K changes vLLM survives)
  controller  acceptance-aware: K = argmax_K E(K; a) / T(batch, K), where
              a      = live estimate of the per-token acceptance rate
                       (exponential moving average of accepted tokens and rejections)
              T(B,K) = profiled step time, SPEC_COST_MODEL = path to cost_model.json

Other settings:
  SPEC_BETA          moving-average weight per step (default 0.05, about 20 steps)
  SPEC_PRIOR_ALPHA   starting estimate of a (default 0.7)
  SPEC_PROBE_EVERY   while K = 0 there is no acceptance data; every this many such
                     steps, draft one step with K = 1 to refresh the estimate (default 50)
  SPEC_MAX_UP        controller only: raise K by at most this much per step
                     (default: no limit)
  SPEC_STEP_LOG      CSV with one row per step (batch, tokens, K, step time)
  SPEC_WINDOW_LOG    CSV with one row per second (K, a, acceptance) for timelines

vLLM must be started with dynamic speculative decoding on
("num_speculative_tokens_per_batch_size" in --speculative-config) and with
num_speculative_tokens >= the largest K used.
"""
import json
import os
import sys
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costmodel  # noqa: E402

STEP_HEADER = "wall_time,batch,decode_reqs,prefill_tokens,spec_tokens,k_next,step_ms\n"
WINDOW_HEADER = ("wall_time,mode,steps,mean_batch,k_min,k_max,k_mean,alpha_est,"
                 "req_steps_with_drafts,draft_tokens,accepted_tokens,rejections\n")


class _SpecBase:
    """The shared logic; SpecScheduler (async, vLLM's default) and
    SyncSpecScheduler (for --no-async-scheduling) are defined at the bottom."""
    WINDOW_S = 1.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "dynamic_sd_lookup", None) is None:
            raise RuntimeError(
                "Dynamic speculative decoding is off. Start vLLM with "
                "num_speculative_tokens_per_batch_size in --speculative-config.")
        self.max_batch = len(self.dynamic_sd_lookup) - 1
        self.k_max = self.num_spec_tokens
        self.mode = os.environ.get("SPEC_MODE", "fixed")

        if self.mode == "fixed":
            self._write_lookup([0] + [int(os.environ.get("SPEC_K", "3"))] * self.max_batch)
        elif self.mode == "table":
            with open(os.environ["SPEC_TABLE"]) as f:
                ranges = json.load(f)
            self._write_lookup(costmodel.ranges_to_lookup(ranges, self.max_batch))
        elif self.mode == "pattern":
            self.pattern = []
            for part in os.environ["SPEC_PATTERN"].split(","):
                k, n = part.split(":")
                self.pattern += [int(k)] * int(n)
            self.pattern_pos = 0
            self._write_lookup([0] + [self.pattern[0]] * self.max_batch)
        elif self.mode == "controller":
            cost = costmodel.load_cost_model(os.environ["SPEC_COST_MODEL"])
            self.candidates = sorted(k for k in cost if 0 <= k <= self.k_max)
            self.ms_table = costmodel.step_ms_table(cost, self.max_batch)
            self.beta = float(os.environ.get("SPEC_BETA", "0.05"))
            self.probe_every = int(os.environ.get("SPEC_PROBE_EVERY", "50"))
            prior = float(os.environ.get("SPEC_PRIOR_ALPHA", "0.7"))
            self.acc_ema, self.rej_ema = prior, 1.0 - prior   # pseudo-counts
            self.alpha = prior
            self.alpha_in_lookup = None
            self.steps_without_data = 0
            self.probing = False
            max_up = os.environ.get("SPEC_MAX_UP")
            self.max_up = int(max_up) if max_up else None
            self.last_k = None
            self.desired = None
            self._refresh_lookup()
        else:
            raise ValueError(f"Unknown SPEC_MODE={self.mode}")
        for k in set(self.dynamic_sd_lookup[1:]):
            if not 0 <= k <= self.k_max:
                raise ValueError(f"K={k} is outside 0..{self.k_max}")

        # Per-step accumulators (filled by make_spec_decoding_stats between steps)
        self.s_acc = self.s_rej = self.s_draft = self.s_req = 0
        self.prev = None                      # (time, batch, decode, prefill, spec, k)
        self.step_log = self._open(os.environ.get("SPEC_STEP_LOG"), STEP_HEADER)
        self.window_log = self._open(os.environ.get("SPEC_WINDOW_LOG"), WINDOW_HEADER)
        self._new_window(time.time())

    # ------------------------------------------------------------------ lookup
    def _write_lookup(self, lookup):
        dst = self.dynamic_sd_lookup
        for b in range(1, len(dst)):
            dst[b] = lookup[b]

    def _refresh_lookup(self):
        self.desired = costmodel.lookup_for_alpha(
            self.ms_table, self.alpha, self.candidates, self.max_batch)
        self._apply_desired()
        self.alpha_in_lookup = self.alpha

    def _apply_desired(self):
        """Write the desired table; with SPEC_MAX_UP, no entry may exceed the K used
        in the previous step by more than SPEC_MAX_UP."""
        if self.max_up is None or self.last_k is None:
            self._write_lookup(self.desired)
        else:
            cap = self.last_k + self.max_up
            self._write_lookup([0] + [min(k, cap) for k in self.desired[1:]])

    # ------------------------------------------------------------- controller
    def _controller_step(self):
        if self.probing:                     # the probe step was just scheduled
            self.probing = False
            self._refresh_lookup()
        drafted = self.s_acc + self.s_rej
        if drafted > 0:
            b = self.beta
            self.acc_ema = (1 - b) * self.acc_ema + b * self.s_acc
            self.rej_ema = (1 - b) * self.rej_ema + b * self.s_rej
            self.alpha = self.acc_ema / (self.acc_ema + self.rej_ema)
            self.steps_without_data = 0
        else:
            self.steps_without_data += 1
        if self.steps_without_data >= self.probe_every and 1 in self.candidates:
            self._write_lookup([0] + [1] * self.max_batch)   # one-step probe
            self.probing = True
            self.steps_without_data = 0
        elif abs(self.alpha - self.alpha_in_lookup) > 0.005:
            self._refresh_lookup()
        elif self.max_up is not None:
            self._apply_desired()               # the cap moves with the last K used

    # --------------------------------------------------------------- schedule
    def schedule(self, *args, **kwargs):
        now_wall, now = time.time(), time.monotonic()
        if self.mode == "controller":
            self._controller_step()
        elif self.mode == "pattern":
            self._write_lookup([0] + [self.pattern[self.pattern_pos]] * self.max_batch)
            self.pattern_pos = (self.pattern_pos + 1) % len(self.pattern)
        self._fold_step_stats()

        out = super().schedule(*args, **kwargs)

        batch = len(out.num_scheduled_tokens)
        spec = out.scheduled_spec_decode_tokens
        decode = prefill = spec_tokens = 0
        for req_id, n in out.num_scheduled_tokens.items():
            s = len(spec.get(req_id, ()))
            spec_tokens += s
            if n == 1 + s:
                decode += 1
            else:
                prefill += n
        k_next = out.num_spec_tokens_to_schedule
        if self.mode == "controller" and batch:
            self.last_k = k_next

        # Under async scheduling, the gap between consecutive scheduling calls is
        # the run time of the step scheduled at the previous call.
        if self.prev is not None and batch > 0:
            p_now, p_batch, p_dec, p_pre, p_spec, p_k = self.prev
            gap_ms = 1000 * (now - p_now)
            if p_batch > 0 and gap_ms < 2000 and self.step_log:
                self.step_log.write(f"{now_wall:.3f},{p_batch},{p_dec},{p_pre},"
                                    f"{p_spec},{p_k},{gap_ms:.2f}\n")
        self.prev = (now, batch, decode, prefill, spec_tokens, k_next)

        if batch:
            self.w_steps += 1
            self.w_batch += batch
            self.w_ks.append(k_next)
        if now_wall - self.w_start >= self.WINDOW_S:
            self._flush_window(now_wall)
        return out

    # ------------------------------------------------------ acceptance stats
    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens,
                                 num_accepted_tokens, *args, **kwargs):
        if num_draft_tokens > 0:
            self.s_req += 1
            self.s_draft += num_draft_tokens
            self.s_acc += num_accepted_tokens
            if num_accepted_tokens < num_draft_tokens:
                self.s_rej += 1                  # this draft stopped at a wrong guess
        return super().make_spec_decoding_stats(
            spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
            *args, **kwargs)

    def _fold_step_stats(self):
        self.w_req += self.s_req
        self.w_draft += self.s_draft
        self.w_acc += self.s_acc
        self.w_rej += self.s_rej
        self.s_acc = self.s_rej = self.s_draft = self.s_req = 0

    # ---------------------------------------------------------------- logging
    @staticmethod
    def _open(path, header):
        if not path:
            return None
        f = open(path, "w", buffering=1)
        f.write(header)
        return f

    def _new_window(self, now_wall):
        self.w_start = now_wall
        self.w_steps = self.w_batch = 0
        self.w_ks = []
        self.w_req = self.w_draft = self.w_acc = self.w_rej = 0

    def _flush_window(self, now_wall):
        if self.window_log and self.w_steps:
            ks = self.w_ks
            alpha = f"{self.alpha:.4f}" if self.mode == "controller" else ""
            self.window_log.write(
                f"{self.w_start:.3f},{self.mode},{self.w_steps},"
                f"{self.w_batch / self.w_steps:.1f},{min(ks)},{max(ks)},"
                f"{sum(ks) / len(ks):.2f},{alpha},{self.w_req},{self.w_draft},"
                f"{self.w_acc},{self.w_rej}\n")
        self._new_window(now_wall)


class SpecScheduler(_SpecBase, AsyncScheduler):
    """vLLM's default (async scheduling)."""


class SyncSpecScheduler(_SpecBase, Scheduler):
    """For vLLM started with --no-async-scheduling."""

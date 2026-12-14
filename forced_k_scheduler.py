"""Step 3 feasibility test: change vLLM's draft length K while it is serving.

ForcedKScheduler subclasses vLLM's default scheduler (AsyncScheduler). Before
every scheduling step it overwrites vLLM's dynamic speculative-decoding lookup
(batch size -> K) so that every batch size uses the K of the current phase.

Environment variables:
  FORCED_K_SCHEDULE  phases as "K:seconds,...", default "5:60,1:60,0:60,3:60"
                     (K=5 for 60 s, then K=1 for 60 s, ...; the last K is kept).
                     The clock starts at the first step that schedules requests.
  FORCED_K_LOG       CSV file for per-window statistics (default forced_k_log.csv)

vLLM must be started with dynamic speculative decoding on, i.e. with
"num_speculative_tokens_per_batch_size" in --speculative-config, and with
"num_speculative_tokens" >= every K in the schedule.
"""
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

CSV_HEADER = ("t_s,phase_k,crosses_phase_change,scheduled_k,steps,mean_batch,mean_step_ms,"
              "req_steps_with_drafts,draft_tokens,accepted_tokens,rejections,"
              "acceptance_length,alpha_hat\n")


def parse_schedule(spec):
    phases = []
    for part in spec.split(","):
        k, seconds = part.split(":")
        phases.append((int(k), float(seconds)))
    return phases


class ForcedKScheduler(AsyncScheduler):
    WINDOW_S = 2.0  # log one CSV row per 2 seconds

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "dynamic_sd_lookup", None) is None:
            raise RuntimeError(
                "Dynamic speculative decoding is off. Start vLLM with "
                "num_speculative_tokens_per_batch_size in --speculative-config.")
        self.phases = parse_schedule(
            os.environ.get("FORCED_K_SCHEDULE", "5:60,1:60,0:60,3:60"))
        for k, _ in self.phases:
            if not 0 <= k <= self.num_spec_tokens:
                raise ValueError(f"K={k} is outside 0..{self.num_spec_tokens} "
                                 "(raise num_speculative_tokens)")
        self.t0 = None
        self.current_k = None
        self._set_k(self.phases[0][0])
        self.log = open(os.environ.get("FORCED_K_LOG", "forced_k_log.csv"), "w",
                        buffering=1)
        self.log.write(CSV_HEADER)
        self._new_window(time.monotonic(), prev_step=None)

    # --- controlling K -------------------------------------------------------
    def _set_k(self, k):
        if k != self.current_k:
            lookup = self.dynamic_sd_lookup
            for batch_size in range(1, len(lookup)):  # index 0 is unused
                lookup[batch_size] = k
            self.current_k = k

    def _phase_k(self, now):
        elapsed = now - self.t0
        for k, seconds in self.phases:
            if elapsed < seconds:
                return k
            elapsed -= seconds
        return self.phases[-1][0]

    def schedule(self, *args, **kwargs):
        now = time.monotonic()
        if self.t0 is not None:
            self._set_k(self._phase_k(now))
        out = super().schedule(*args, **kwargs)

        batch = len(out.num_scheduled_tokens)
        if self.t0 is None:
            if batch == 0:
                return out
            self.t0 = now                      # first real step starts the clock
            self._new_window(now, prev_step=None)
        if batch:
            self.w_steps += 1
            self.w_batch += batch
            self.w_k = out.num_spec_tokens_to_schedule
            if self.w_prev_step is not None:
                self.w_step_s += now - self.w_prev_step
                self.w_step_n += 1
            self.w_prev_step = now
        if now - self.w_start >= self.WINDOW_S:
            self._flush(now)
        return out

    # --- measuring acceptance ------------------------------------------------
    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens,
                                 num_accepted_tokens, *args, **kwargs):
        if self.t0 is not None and num_draft_tokens > 0:
            self.w_req_steps += 1
            self.w_draft += num_draft_tokens
            self.w_acc += num_accepted_tokens
            if num_accepted_tokens < num_draft_tokens:
                self.w_rej += 1            # this draft stopped at a wrong guess
        return super().make_spec_decoding_stats(
            spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
            *args, **kwargs)

    # --- logging -------------------------------------------------------------
    def _new_window(self, now, prev_step):
        self.w_start = now
        self.w_steps = self.w_batch = self.w_step_n = 0
        self.w_step_s = 0.0
        self.w_req_steps = self.w_draft = self.w_acc = self.w_rej = 0
        self.w_k = None
        self.w_prev_step = prev_step

    def _flush(self, now):
        steps = self.w_steps
        acc_len = 1 + self.w_acc / self.w_req_steps if self.w_req_steps else ""
        alpha = (self.w_acc / (self.w_acc + self.w_rej)
                 if self.w_acc + self.w_rej else "")
        self.log.write(",".join(str(x) for x in [
            f"{self.w_start - self.t0:.1f}",
            self._phase_k(self.w_start),
            int(self._phase_k(self.w_start) != self._phase_k(now)),
            "" if self.w_k is None else self.w_k,
            steps,
            f"{self.w_batch / steps:.1f}" if steps else "",
            f"{1000 * self.w_step_s / self.w_step_n:.1f}" if self.w_step_n else "",
            self.w_req_steps, self.w_draft, self.w_acc, self.w_rej,
            f"{acc_len:.2f}" if acc_len != "" else "",
            f"{alpha:.3f}" if alpha != "" else "",
        ]) + "\n")
        self._new_window(now, prev_step=self.w_prev_step)

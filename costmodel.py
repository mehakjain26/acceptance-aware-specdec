"""Pure-Python helpers shared by the scheduler and the offline scripts.

Cost model: for each draft length K, a list of (batch size, step time in ms) points
from profiling. Step time at any batch size is read off by linear interpolation
(and linear extrapolation past the last point).
"""
import json


def expected_tokens(k, alpha):
    """E(K) = 1 + a + a^2 + ... + a^K: tokens produced per request per step,
    assuming each draft token is accepted independently with probability a
    (Leviathan et al., ICML 2023)."""
    return sum(alpha ** i for i in range(k + 1))


def load_cost_model(path):
    with open(path) as f:
        raw = json.load(f)
    return {int(k): (v["batch"], v["ms"]) for k, v in raw["step_ms"].items()}


def step_ms(cost_model, k, batch):
    xs, ys = cost_model[k]
    if batch <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if batch <= xs[i]:
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            return y0 + (y1 - y0) * (batch - x0) / (x1 - x0)
    x0, x1, y0, y1 = xs[-2], xs[-1], ys[-2], ys[-1]          # extrapolate
    return y1 + (y1 - y0) * (batch - x1) / (x1 - x0)


def step_ms_table(cost_model, max_batch):
    """step_ms for every K and every batch size 1..max_batch (index 0 unused)."""
    return {k: [0.0] + [step_ms(cost_model, k, b) for b in range(1, max_batch + 1)]
            for k in cost_model}


def best_k(ms_table, batch, alpha, candidates):
    """K that maximizes expected tokens per millisecond. Ties go to the smaller K."""
    best, best_rate = None, -1.0
    for k in sorted(candidates):
        rate = expected_tokens(k, alpha) / ms_table[k][batch]
        if rate > best_rate * (1 + 1e-9):
            best, best_rate = k, rate
    return best


def lookup_for_alpha(ms_table, alpha, candidates, max_batch):
    """Dense batch-size -> K list (index 0 unused), as vLLM's scheduler stores it."""
    return [0] + [best_k(ms_table, b, alpha, candidates) for b in range(1, max_batch + 1)]


def lookup_to_ranges(lookup):
    """Compress a dense lookup into vLLM's [[first_batch, last_batch, K], ...] format."""
    ranges = []
    for b in range(1, len(lookup)):
        if ranges and ranges[-1][2] == lookup[b]:
            ranges[-1][1] = b
        else:
            ranges.append([b, b, lookup[b]])
    return ranges


def ranges_to_lookup(ranges, max_batch):
    lookup = [0] * (max_batch + 1)
    last_k = ranges[0][2]
    for b in range(1, max_batch + 1):
        for lo, hi, k in ranges:
            if lo <= b <= hi:
                last_k = k
                break
        lookup[b] = last_k            # gaps carry the previous K forward, as vLLM does
    return lookup

"""Exact 0/1 knapsack solver (make.fun: 0/1 Knapsack Blitz).

Reads the single batch file mounted under /input, writes one optimal total
value per case to /output/<id>.out. Standard input is closed and standard
output is not read, so this program prints nothing.

Per case, after dropping items heavier than W and items of value 0:
  * usable items all fit          -> their total value
  * n * W <= 2,000,000            -> SWAR-packed DP over capacities (one
                                     Python big int holds dp[0..W] in lanes;
                                     ~11 C-level big-int ops per item)
  * n * total value <= 2,000,000  -> DP over values (min weight per value)
  * n <= 30                       -> meet in the middle (dominated subsets
                                     pruned, binary search on the other half)
  * otherwise (cannot happen per the kit's bounds) -> Pareto-frontier DP
"""

import os

LIMIT = 2000000


def _dp_capacity(items, W, total_v):
    # SWAR-packed DP over capacities. dp[0..W] is packed into one big int,
    # one lane of F bits per capacity: B value bits + 1 guard bit on top.
    # B = total_v.bit_length(), so every subset sum (< 2**B) fits in a lane.
    # Per item the transition dp_new[j] = max(dp[j], dp[j-w] + v) is:
    #   cand = ((dp + v*R) << w*F) & LANEMASK   (dp[j-w] + v in lane j)
    #   d    = (dp | H) - cand                  (guard bit = 1 iff dp >= cand)
    #   dp   = (dp & m) | (cand & ~m)           (lane-wise max)
    # where R has a 1 in every lane's LSB, H has every lane's guard bit, and
    # m expands d's guard bits to whole lanes. Correctness hinges on two
    # facts, both true here:
    #   * dp[j] + v <= total_v for every lane (the subset behind dp[j] plus
    #     this not-yet-used item is a valid subset), so the lane sums in
    #     dp + v*R never carry into a guard bit or the next lane.
    #   * In (dp | H) - cand the guard bit of the minuend is 1 and of the
    #     subtrahend 0, so a borrow from a lane's value bits is absorbed by
    #     its own guard bit and never crosses into the next lane.
    B = total_v.bit_length() or 1
    F = B + 1
    lanes = W + 1
    R = ((1 << (F * lanes)) - 1) // ((1 << F) - 1)
    H = R << B
    M1 = (1 << F) - 1
    LANEMASK = (1 << (F * lanes)) - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * R) << (w * F)) & LANEMASK
        d = (dp | H) - cand
        m = ((d & H) >> B) * M1
        dp = (dp & m) | (cand & ~m)
    return (dp >> (W * F)) & ((1 << B) - 1)


def _dp_value(items, W, total_v):
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    return max(val for val, wt in enumerate(dp) if wt <= W)


def _pruned_subsets(part, W):
    res = [(0, 0)]
    for w, v in part:
        res += [(a + w, b + v) for a, b in res if a + w <= W]
    res.sort()
    pruned = []
    best = -1
    for a, b in res:
        if b > best:
            pruned.append((a, b))
            best = b
    return pruned


def _meet_in_the_middle(items, W):
    from bisect import bisect_right
    half = len(items) // 2
    left = _pruned_subsets(items[:half], W)
    right = _pruned_subsets(items[half:], W)
    rw = [a for a, _ in right]
    rv = [b for _, b in right]
    ans = 0
    for a, b in left:
        i = bisect_right(rw, W - a) - 1
        if i >= 0:
            tot = b + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _pareto(items, W):
    frontier = [(0, 0)]
    for w, v in items:
        merged = frontier + [(a + w, b + v) for a, b in frontier
                             if a + w <= W]
        merged.sort()
        frontier = []
        best = -1
        for a, b in merged:
            if b > best:
                frontier.append((a, b))
                best = b
    return frontier[-1][1] if frontier else 0


def _solve_case(items, W):
    usable = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if w <= W and v > 0:
            usable.append((w, v))
            total_w += w
            total_v += v
    if not usable:
        return 0
    if total_w <= W:
        return total_v
    n = len(usable)
    cost_cap = n * W
    cost_val = n * total_v
    if cost_cap <= LIMIT and cost_cap <= cost_val:
        return _dp_capacity(usable, W, total_v)
    if cost_val <= LIMIT:
        return _dp_value(usable, W, total_v)
    if n <= 30:
        return _meet_in_the_middle(usable, W)
    return _pareto(usable, W)


def main():
    names = os.listdir('/input')
    in_name = names[0]
    with open('/input/' + in_name, 'rb') as f:
        nums = list(map(int, f.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        append(str(_solve_case(items, W)))
    out_id = in_name[:-3] if in_name.endswith('.in') else in_name
    with open('/output/' + out_id + '.out', 'w') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()

"""Exact 0/1 knapsack solver (make.fun: 0/1 Knapsack Blitz).

Reads the single batch file mounted under /input, writes one optimal total
value per case to /output/<id>.out. Standard input is closed and standard
output is not read, so this program prints nothing.

Per case, after dropping items heavier than W and items of value 0:
  * usable items all fit          -> their total value
  * n * W <= 2,000,000            -> DP over capacities (list-comprehension
                                     inner loop, one slice copy per item)
  * n * total value <= 2,000,000  -> DP over values (min weight per value)
  * n <= 30                       -> meet in the middle (dominated subsets
                                     pruned, binary search on the other half)
  * otherwise (cannot happen per the kit's bounds) -> Pareto-frontier DP
"""

import os

LIMIT = 2000000


def _dp_capacity(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        # RHS is built fully before the slice assignment, so dp on the
        # right is the previous row: dp_new[w+i] = max(dp[w+i], dp[i]+v).
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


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
        return _dp_capacity(usable, W)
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

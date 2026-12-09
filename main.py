"""Exact 0/1 knapsack solver (make.fun: 0/1 Knapsack Blitz).

Reads the single batch file mounted under /input, writes one optimal total
value per case to /output/<id>.out. Standard input is closed and standard
output is not read, so this program prints nothing.

Per case, after dropping items heavier than W and items of value 0:
  * usable items all fit          -> their total value
  * small n with no cheap DP      -> branch and bound (density order,
                                     fractional bound, fixed node budget);
                                     if the budget runs out, fall through
                                     to the exact methods below
  * DP over capacities or values  -> SWAR-packed DP: the whole DP row is
                                     packed into one Python big int, one
                                     lane per state, so each item costs a
                                     handful of C-level big-int ops. The
                                     branch with the smaller estimated
                                     packed size wins.
  * n <= 30                       -> meet in the middle (subsets packed
                                     into single ints, dominated pruned)
  * otherwise (cannot happen per the kit's bounds) -> Pareto-frontier DP
"""

import os

LIMIT = 2000000
BNB_BUDGET = 20000
BNB_SKIP = 200000


def _rep_unit(F, lanes):
    # Big int with a 1 in the least significant bit of every F-bit lane,
    # built by repeated doubling: log2(lanes) big-int ops instead of a
    # full division.
    R = 1
    block = 1
    while block < lanes:
        take = block if block < lanes - block else lanes - block
        add = R if take == block else R & ((1 << (take * F)) - 1)
        R |= add << (block * F)
        block += take
    return R


def _lp_upper_bound(items, W, total_v):
    # Fractional-knapsack upper bound on the optimum value, computed in
    # float-density order with integer fill arithmetic, plus the largest
    # item value as margin. Float order can only misplace items whose
    # densities agree to ~1e-12 relative, and swapping such items moves
    # the bound by far less than that margin, so the result is a true
    # upper bound for the input ranges here (and it is only ever used to
    # size or cap DP state, never as an answer).
    max_v = 0
    for _, v in items:
        if v > max_v:
            max_v = v
    cap = W
    ub = 0
    for w, v in sorted(items,
                       key=lambda wv: wv[1] / wv[0] if wv[0] else float('inf'),
                       reverse=True):
        if w <= cap:
            cap -= w
            ub += v
        else:
            ub += (cap * v) // w
            break
    ub += max_v
    return total_v if ub > total_v else ub


def _dp_capacity(items, W, total_v):
    # SWAR-packed DP over capacities. dp[0..W] is packed into one big int,
    # one lane of F bits per capacity: B value bits + 1 guard bit on top.
    # B = total_v.bit_length(), so every subset sum (< 2**B) fits in a lane.
    # Per item the transition dp_new[j] = max(dp[j], dp[j-w] + v) is:
    #   cand = ((dp + v*R) << w*F) & LANEMASK   (dp[j-w] + v in lane j)
    #   d    = (dp | H) - cand                  (guard bit = 1 iff dp >= cand)
    #   dp   = cand ^ ((dp ^ cand) & m)         (lane-wise max, m expands
    #                                            d's guard bits to lanes)
    # Correctness hinges on two facts, both true here:
    #   * dp[j] + v <= total_v for every lane (the subset behind dp[j] plus
    #     this not-yet-used item is a valid subset), so the lane sums in
    #     dp + v*R never carry into a guard bit or the next lane.
    #   * In (dp | H) - cand the guard bit of the minuend is 1 and of the
    #     subtrahend 0, so a borrow from a lane's value bits is absorbed by
    #     its own guard bit and never crosses into the next lane.
    # When items vastly outnumber capacities, first cut each weight class
    # to its W // w highest values: at most W // w items of weight w can
    # ever be taken, and if k of them are taken the best k values do at
    # least as well at the same weight, so the cut is exact.
    if len(items) > 4 * (W + 1):
        groups = {}
        for w, v in items:
            groups.setdefault(w, []).append(v)
        items = []
        total_v = 0
        for w, vals in groups.items():
            if w:
                k = W // w
                if len(vals) > k:
                    vals.sort(reverse=True)
                    del vals[k:]
            items += [(w, v) for v in vals]
            total_v += sum(vals)
    B = total_v.bit_length() or 1
    F = B + 1
    lanes = W + 1
    R = _rep_unit(F, lanes)
    H = R << B
    M1 = (1 << F) - 1
    LANEMASK = (1 << (F * lanes)) - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * R) << (w * F)) & LANEMASK
        d = (dp | H) - cand
        m = ((d & H) >> B) * M1
        dp = cand ^ ((dp ^ cand) & m)
    return (dp >> (W * F)) & ((1 << B) - 1)


def _dp_value(items, W, total_w, max_w, total_v):
    # SWAR-packed DP over values: lane j holds the minimum weight that
    # achieves total value j, or INF = total_w + 1 when unreachable.
    # Same guard-bit machinery as _dp_capacity with the operands swapped
    # for a lane-wise minimum:
    #   cand = ((dp << v*F) + w*R) & LANEMASK   (dp[j-v] + w in lane j)
    #   d    = (dp | H) - cand                  (guard bit = 1 iff dp >= cand)
    #   dp   = dp ^ ((dp ^ cand) & m)           (lane-wise min, m expands
    #                                            d's guard bits to lanes)
    # Lane contents stay below 2**B: a real lane is a subset weight
    # (<= total_w), an unreachable lane is INF, and a candidate adds one
    # more item weight, so nothing exceeds total_w + max_w + 1 < 2**B
    # with B = (total_w + max_w + 1).bit_length().
    # The answer is the largest j whose lane is <= W; a second guard-bit
    # pass compares every lane against W at once and the highest set
    # guard bit gives j directly. That pass needs W < 2**B, which holds
    # because this branch only runs when total_w > W (else all items fit).
    # Lanes only go up to the LP upper bound on the optimum value: values
    # grow along every transition, so no subset worth tracking exceeds it.
    if total_v >= 1000:
        total_v = _lp_upper_bound(items, W, total_v)
    INF = total_w + 1
    B = (total_w + max_w + 1).bit_length()
    F = B + 1
    lanes = total_v + 1
    R = _rep_unit(F, lanes)
    H = R << B
    M1 = (1 << F) - 1
    LANEMASK = (1 << (F * lanes)) - 1
    dp = INF * R - INF
    for w, v in items:
        cand = ((dp << (v * F)) + w * R) & LANEMASK
        d = (dp | H) - cand
        m = ((d & H) >> B) * M1
        dp = dp ^ ((dp ^ cand) & m)
    d = ((W * R) | H) - dp
    return ((d & H).bit_length() - 1 - B) // F


def _bnb(items, W):
    # Exact branch and bound over items sorted by decreasing density,
    # pruned by the fractional-knapsack bound. Returns the optimum, or
    # None when the node budget is exhausted first (the caller then uses
    # another exact method). Zero-weight items are free value: they are
    # summed up front, which also keeps the density sort away from w = 0.
    base = 0
    rest = []
    for w, v in items:
        if w:
            rest.append((w, v))
        else:
            base += v
    if not rest:
        return base
    rest.sort(key=lambda wv: wv[1] / wv[0], reverse=True)
    ws = [w for w, _ in rest]
    vs = [v for _, v in rest]
    n = len(rest)
    state = [0, 0, False]  # best, nodes, exhausted

    def rec(i, cw, cv):
        if state[2]:
            return
        state[1] += 1
        if state[1] > BNB_BUDGET:
            state[2] = True
            return
        if cv > state[0]:
            state[0] = cv
        if i == n:
            return
        cap = W - cw
        bound = cv
        j = i
        while j < n and ws[j] <= cap:
            cap -= ws[j]
            bound += vs[j]
            j += 1
        if j < n and cap:
            bound += (cap * vs[j]) // ws[j] + 1
        if bound <= state[0]:
            return
        if cw + ws[i] <= W:
            rec(i + 1, cw + ws[i], cv + vs[i])
        rec(i + 1, cw, cv)

    rec(0, 0, 0)
    if state[2]:
        return None
    return base + state[0]


def _prune_packed(res, VMASK):
    # Sort packed subsets by (weight, value) and keep only Pareto-optimal
    # ones: scanning in ascending weight, a subset survives only when its
    # value beats every lighter subset's value.
    res.sort()
    out = []
    best = -1
    for p in res:
        b = p & VMASK
        if b > best:
            out.append(p)
            best = b
    return out


def _packed_frontier(part, W, VBITS, VMASK):
    # All subsets of part with weight <= W, each packed into one int as
    # (weight << VBITS) | value, pruned to the Pareto frontier: returns
    # parallel (weights, values) lists, weights ascending and values
    # strictly increasing. Subset value sums never reach 2**VBITS
    # because VBITS covers the total value of every item. Whenever the
    # subset list grows past 256 entries it is pruned back to the
    # frontier; if a prune barely shrinks the list (near-linear data,
    # where almost every subset is Pareto-optimal) pruning stops for
    # this half instead of paying for sorts that buy nothing.
    res = [0]
    active = True
    for w, v in part:
        delta = (w << VBITS) | v
        res += [p + delta for p in res if (p >> VBITS) + w <= W]
        if active and len(res) > 256:
            before = len(res)
            res = _prune_packed(res, VMASK)
            if len(res) > 0.7 * before:
                active = False
    res = _prune_packed(res, VMASK)
    pw = [p >> VBITS for p in res]
    pv = [p & VMASK for p in res]
    return pw, pv


def _meet_in_the_middle(items, W, total_v):
    from bisect import bisect_right
    VBITS = total_v.bit_length() or 1
    VMASK = (1 << VBITS) - 1
    half = len(items) // 2
    lw, lv = _packed_frontier(items[:half], W, VBITS, VMASK)
    rw, rv = _packed_frontier(items[half:], W, VBITS, VMASK)
    ans = 0
    for a, b in zip(lw, lv):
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
    max_w = 0
    for w, v in items:
        if w <= W and v > 0:
            usable.append((w, v))
            total_w += w
            total_v += v
            if w > max_w:
                max_w = w
    if not usable:
        return 0
    if total_w <= W:
        return total_v
    n = len(usable)
    cost_cap = n * W
    cost_val = n * total_v
    if n <= 30 and cost_cap > BNB_SKIP and cost_val > BNB_SKIP:
        # Branch and bound only pays when item densities spread out; with
        # near-uniform densities its bound barely prunes (the classic
        # hard case), so skip straight to the exact DP / MITM below.
        dens = sorted(v / w if w else float('inf') for w, v in usable)
        if dens[(3 * n) // 4] > 1.05 * dens[n // 4]:
            ans = _bnb(usable, W)
            if ans is not None:
                return ans
    cap_ok = cost_cap <= LIMIT
    val_ok = cost_val <= LIMIT
    if cap_ok and val_ok:
        est_cap = n * (W + 1) * (total_v.bit_length() + 1)
        est_val = n * (total_v + 1) * ((total_w + max_w + 1).bit_length() + 1)
        if est_cap <= est_val:
            return _dp_capacity(usable, W, total_v)
        return _dp_value(usable, W, total_w, max_w, total_v)
    if cap_ok:
        return _dp_capacity(usable, W, total_v)
    if val_ok:
        return _dp_value(usable, W, total_w, max_w, total_v)
    if n <= 30:
        return _meet_in_the_middle(usable, W, total_v)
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
        seg = nums[pos:pos + 2 * n]
        pos += 2 * n
        append(str(_solve_case(list(zip(seg[0::2], seg[1::2])), W)))
    out_id = in_name[:-3] if in_name.endswith('.in') else in_name
    with open('/output/' + out_id + '.out', 'w') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()

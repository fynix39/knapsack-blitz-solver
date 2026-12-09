"""Exact 0/1 knapsack batch solver (make.fun "0/1 Knapsack Blitz").

Reads the single batch file /input/<id>.in and writes one answer per case
to /output/<id>.out.  Every case is solved exactly.  The tests bound each
case by at least one of: n * capacity, n * total value, n <= 30, or
everything fits, and the method adapts to the shape of the case:

  * if every item fits, the answer is the sum of the values (checked with
    one C-speed pass over the weights, before any tuples are built);
  * unusable items (heavier than the capacity, or worthless) are dropped,
    and when many items share few weights only the most valuable copies
    of each weight that could ever be taken are kept;
  * when few distinct values repeat over many items, a DP over values is
    run group by group: taking k items of one value optimally means the
    k lightest, whose prefix weights are convex, so each group's
    transition is a monotone divide-and-conquer sweep;
  * small cases use meet-in-the-middle;
  * other cases first try branch and bound in value-density order with
    the fractional-knapsack bound (exact integer arithmetic), under a
    node budget -- random instances usually close in a few hundred
    nodes, and the budget caps the waste when they do not;
  * the fallback grows the Pareto frontier of nondominated
    (weight, value) pairs encoded as single numbers
    (weight << shift | value, as floats when that stays exact), heaviest
    item first, handing over to a DP table over the cheaper feasible
    dimension (capacity or total value) if the frontier grows large,
    or restarting as meet-in-the-middle on few-item cases with no
    feasible DP dimension.
"""

import os
from bisect import bisect_left, bisect_right
from operator import itemgetter

INF = 10 ** 30
_first = itemgetter(0)
_second = itemgetter(1)


def _mitm_tuple(items, cap):
    """Meet in the middle with (weight, value) tuples; best for tiny n."""
    half = len(items) // 2

    def subsets(part):
        pairs = [(0, 0)]
        for wi, vi in part:
            pairs += [(w + wi, v + vi) for w, v in pairs if w + wi <= cap]
        return pairs

    left = subsets(items[:half])
    right = subsets(items[half:])
    right.sort()
    weights = []
    values = []
    best = -1
    for w, v in right:
        if v > best:
            weights.append(w)
            values.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(weights, cap - w) - 1
        if i >= 0 and v + values[i] > ans:
            ans = v + values[i]
    return ans


def _mitm_encoded(items, cap, total_value):
    """Meet in the middle on integer-encoded subset keys, for n near 30."""
    shift = max(1, total_value.bit_length())
    mask = (1 << shift) - 1
    half = len(items) // 2

    def subsets(part):
        keys = [0]
        for wi, vi in part:
            add = (wi << shift) + vi
            limit = (cap - wi + 1) << shift
            keys += [x + add for x in keys if x < limit]
        return keys

    left = subsets(items[:half])
    right = subsets(items[half:])
    right.sort()
    frontier = []
    append = frontier.append
    best = -1
    for x in right:
        v = x & mask
        if v > best:
            append(x)
            best = v
    ans = 0
    for x in left:
        i = bisect_left(frontier, (cap - (x >> shift) + 1) << shift) - 1
        if i >= 0:
            total = (x & mask) + (frontier[i] & mask)
            if total > ans:
                ans = total
    return ans


def _group_value_dp(items, cap, total_value):
    """DP over values, one distinct value at a time.

    For a group of items all worth u, taking k of them optimally means
    the k lightest; their prefix weights pref[k] have nondecreasing
    increments (convex).  Written as ndp[v] = min_i dp[i] + pref[(v-i)/u]
    over i = v (mod u), the cost is a convex function of v - i, which
    makes the argmin over i monotone in v (Monge), so each residue
    class mod u is swept by divide and conquer instead of one row
    update per item.
    """
    groups = {}
    for w, v in items:
        groups.setdefault(v, []).append(w)
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    cur_max = 0
    for u, weights in groups.items():
        weights.sort()
        pref = [0]
        for w in weights:
            pref.append(pref[-1] + w)
        m = len(weights)
        new_max = cur_max + u * m
        ndp = [INF] * (total_value + 1)
        for r in range(u):
            if r > new_max:
                break
            top_j = (new_max - r) // u
            # ndp[r + j*u] = min_t dp[r + t*u] + pref[j - t],
            # t in [j - m, j] and r + t*u <= cur_max; argmin t monotone in j.
            stack = [(0, top_j, 0, top_j)]
            while stack:
                lo, hi, tlo, thi = stack.pop()
                if lo > hi:
                    continue
                mid = (lo + hi) // 2
                t_lo = tlo if tlo > mid - m else mid - m
                if t_lo < 0:
                    t_lo = 0
                t_hi = thi if thi < mid else mid
                over = (cur_max - r) // u if r <= cur_max else -1
                if over < t_hi:
                    t_hi = over
                best = INF
                bestt = t_lo
                for t in range(t_lo, t_hi + 1):
                    cand = dp[r + t * u] + pref[mid - t]
                    if cand < best:
                        best = cand
                        bestt = t
                ndp[r + mid * u] = best
                stack.append((lo, mid - 1, tlo, bestt))
                stack.append((mid + 1, hi, bestt, thi))
        dp = ndp
        cur_max = new_max
    ans = 0
    for v in range(total_value + 1):
        if dp[v] <= cap:
            ans = v
    return ans


def _branch_and_bound(items, cap, budget):
    """Exact branch and bound; returns None if the node budget runs out.

    Items are taken in decreasing value density (verified exactly, since
    the fractional bound is only valid in that order) and the bound for
    a node is the fractional knapsack value of the remaining items,
    found by bisecting prefix sums and compared in integer arithmetic.
    """
    ordered = sorted(items, key=lambda x: -x[1] / x[0])
    for (w1, v1), (w2, v2) in zip(ordered, ordered[1:]):
        if v1 * w2 < v2 * w1:
            # Float densities misordered a near-tie; repair exactly with
            # insertion sort on cross-multiplied densities (the float
            # order is already nearly right, so this stays cheap, and
            # it avoids importing fractions just for this case).
            for i in range(1, len(ordered)):
                wi, vi = ordered[i]
                j = i - 1
                while j >= 0 and vi * ordered[j][0] > ordered[j][1] * wi:
                    ordered[j + 1] = ordered[j]
                    j -= 1
                ordered[j + 1] = (wi, vi)
            break
    ws = [w for w, _ in ordered]
    vs = [v for _, v in ordered]
    n = len(ordered)
    cumw = [0] * (n + 1)
    cumv = [0] * (n + 1)
    for i in range(n):
        cumw[i + 1] = cumw[i] + ws[i]
        cumv[i + 1] = cumv[i] + vs[i]
    room = cap
    best = max(vs)
    greedy = 0
    for w, v in ordered:
        if w <= room:
            room -= w
            greedy += v
    if greedy > best:
        best = greedy
    nodes = 0
    stack = [(0, cap, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        i, room, val = pop()
        nodes += 1
        if nodes > budget:
            return None
        if val > best:
            best = val
        if i >= n or room == 0:
            continue
        j = bisect_right(cumw, cumw[i] + room, i + 1, n + 1) - 1
        bound = val + cumv[j] - cumv[i]
        if j < n:
            rem = room - (cumw[j] - cumw[i])
            if (bound - best) * ws[j] + rem * vs[j] <= 0:
                continue
        elif bound <= best:
            continue
        push((i + 1, room, val))
        if ws[i] <= room:
            push((i + 1, room - ws[i], val + vs[i]))
    return best


def _finish_dp(keys, shift, mask, rest, cap, total_value, over_value):
    """Convert a Pareto frontier into a DP table; finish the rest there."""
    if over_value:
        # table[v] = lightest weight achieving value at least v
        table = [INF] * (total_value + 1)
        table[0] = 0
        prev_v = 0
        for x in keys[1:]:
            v = x & mask
            table[prev_v + 1: v + 1] = [x >> shift] * (v - prev_v)
            prev_v = v
        for wi, vi in rest:
            table[vi:] = [a if a <= b + wi else b + wi
                          for a, b in zip(table[vi:], table)]
        return bisect_right(table, cap) - 1
    # table[c] = best value within capacity c
    table = [0] * (cap + 1)
    points = [(x >> shift, x & mask) for x in keys]
    for (w, v), (next_w, _) in zip(points, points[1:] + [(cap + 1, 0)]):
        table[w:next_w] = [v] * (next_w - w)
    for wi, vi in rest:
        table[wi:] = [a if a >= b + vi else b + vi
                      for a, b in zip(table[wi:], table)]
    return table[cap]


def _frontier(items, cap, total_value, dp_dim, dp_over_value):
    """Grow the Pareto frontier of nondominated (weight, value) pairs."""
    items = sorted(items, reverse=True)  # heaviest first: smaller frontier
    n = len(items)
    shift = max(1, total_value.bit_length())
    mask = (1 << shift) - 1
    use_float = (cap + 1).bit_length() + shift <= 53
    if use_float:
        scale = float(1 << shift)
        keys = [0.0]
    else:
        keys = [0]
    for idx, (wi, vi) in enumerate(items):
        if use_float:
            add = wi * scale + vi
            limit = (cap - wi + 1) * scale
        else:
            add = (wi << shift) + vi
            limit = (cap - wi + 1) << shift
        k = bisect_left(keys, limit)
        keys += [x + add for x in keys[:k]]
        keys.sort()
        pruned = []
        append = pruned.append
        if use_float:
            best = -1.0
            for x in keys:
                v = x % scale
                if v > best:
                    append(x)
                    best = v
        else:
            best = -1
            for x in keys:
                v = x & mask
                if v > best:
                    append(x)
                    best = v
        keys = pruned

        remaining = n - idx - 1
        if remaining < 4:
            continue
        if dp_dim is not None and len(keys) > 0.55 * dp_dim and remaining >= 8:
            if use_float:
                keys = [int(x) for x in keys]
            return _finish_dp(keys, shift, mask, items[idx + 1:],
                              cap, total_value, dp_over_value)
        if dp_dim is None and n <= 32 and len(keys) > 3000:
            return _mitm_encoded(items, cap, total_value)
    if use_float:
        return int(keys[-1] % scale)
    return keys[-1] & mask


def _solve_filtered(items, cap):
    """Solve a case whose items all fit individually and have value > 0."""
    if not items:
        return 0
    if sum(map(_first, items)) <= cap:
        return sum(map(_second, items))
    n = len(items)
    if n == 1:
        return items[0][1]

    # Many items over few weights: at most cap // w copies of weight w
    # can ever be taken, so keep only the most valuable ones.
    if cap <= 5000 and n > 4 * (cap + 1):
        if cap <= 1000:
            buckets = [[] for _ in range(cap + 1)]
            for w, v in items:
                buckets[w].append(v)
            grouped = [(w, buckets[w]) for w in range(1, cap + 1) if buckets[w]]
        else:
            by_weight = {}
            for w, v in items:
                by_weight.setdefault(w, []).append(v)
            grouped = list(by_weight.items())
        items = []
        for w, values in grouped:
            values.sort(reverse=True)
            items += [(w, v) for v in values[: cap // w]]
        n = len(items)
        if sum(map(_first, items)) <= cap:
            return sum(map(_second, items))
        if n == 1:
            return items[0][1]

    total_value = sum(map(_second, items))

    if n <= 16:
        return _mitm_tuple(items, cap)

    # Few distinct values over many items: group DP over values is
    # eligible; it goes first only when values repeat so heavily that
    # branch and bound is known to flounder (its bound cannot separate
    # near-identical densities), otherwise it is the fallback.
    group_eligible = False
    group_first = False
    if total_value <= 60_000 and n >= 24:
        distinct = len(set(map(_second, items)))
        if distinct * 4 < n and distinct * total_value <= 3_000_000:
            group_eligible = True
            group_first = distinct <= 6 and n >= 100
    if group_first:
        return _group_value_dp(items, cap, total_value)

    # Cheaper feasible DP dimension, if any (bounds the frontier).
    dp_dim = None
    dp_over_value = False
    if n * cap <= 3_000_000:
        dp_dim = cap
    if n * total_value <= 3_000_000 and (dp_dim is None or total_value < dp_dim):
        dp_dim = total_value
        dp_over_value = True

    # Branch and bound first, unless the frontier is provably tiny.
    # The node budget scales with the meet-in-the-middle fallback cost
    # on few-item cases, and stays small when the frontier is cheap.
    if dp_dim is None or dp_dim > 400:
        budget = (1 << (n // 2 + 1)) if n <= 32 else 3000
        ans = _branch_and_bound(items, cap, budget)
        if ans is not None:
            return ans
        if group_eligible:
            return _group_value_dp(items, cap, total_value)
    return _frontier(items, cap, total_value, dp_dim, dp_over_value)


def solve_case(items, cap):
    return _solve_filtered([(w, v) for w, v in items if w <= cap and v], cap)


def main():
    name = [n for n in os.listdir("/input") if n.endswith(".in")][0]
    with open(os.path.join("/input", name), "rb") as fh:
        tokens = fh.read().split()
    answers = []
    append = answers.append
    pos = 1
    for _ in range(int(tokens[0])):
        count, cap = int(tokens[pos]), int(tokens[pos + 1])
        pos += 2
        weight_tokens = tokens[pos: pos + 2 * count: 2]
        value_tokens = tokens[pos + 1: pos + 2 * count: 2]
        pos += 2 * count
        weights = list(map(int, weight_tokens))
        if sum(weights) <= cap:
            # Everything fits (weights are >= 1, so each fits alone too).
            append(str(sum(map(int, value_tokens))))
        else:
            items = [(w, v) for w, v in zip(weights, map(int, value_tokens))
                     if w <= cap and v]
            append(str(_solve_filtered(items, cap)))
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()

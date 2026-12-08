"""0/1 knapsack solver, exact, Python 3.13 stdlib only.

Reads /input/<id>.in, writes /output/<id>.out. One line per case.
Per case it discards unusable items (weight above capacity, value zero),
takes the all-fit shortcut, then picks the cheapest exact method by
estimated cost: packed big-int DP over capacities, packed big-int DP
over values, list DP over capacities (explicit backward loop for small
W, walrus slice above it), slice DP over values, integer-exact
branch-and-bound with a meet-in-the-middle fallback, or a Pareto
frontier as last resort. No table larger than about two million cells
is ever built; the packed form stores one field per capacity/value.
"""
import os
from bisect import bisect_right
from heapq import merge

IN_DIR = os.environ.get("KS_IN", "/input")
OUT_DIR = os.environ.get("KS_OUT", "/output")
MAX_CELLS = 2000000
LIST_CAP_SMALL = 320
BNB_NODES = 1000
NL = chr(10)

_pack = {}


def _masks(fields, bits):
    key = (fields, bits)
    m = _pack.get(key)
    if m is None:
        total = fields * bits
        full = (1 << total) - 1
        ones = full // ((1 << bits) - 1)
        guard = ones << (bits - 1)
        m = (guard, full, ones, {}, {}, {})
        _pack[key] = m
    return m


def _cap_packed(items, W, total_v):
    bits = total_v.bit_length() + 1
    guard, full, ones, _hi, vb, _lom = _masks(W + 1, bits)
    dp = 0
    gb = bits - 1
    for w, v in items:
        b = vb.get(v)
        if b is None:
            b = v * ones
            vb[v] = b
        # Add the value first, then shift: fields below the item's
        # weight shift in as zero, so no per-weight mask is needed.
        # The add cannot overflow a field: the base holds values of
        # processed items only, so base + v stays under the total.
        c = ((dp + b) << (w * bits)) & full
        d = (dp | guard) - c
        m = d & guard
        m -= m >> gb
        dp = c ^ ((dp ^ c) & m)
    return (dp >> (W * bits)) & ((1 << bits) - 1)


def _cap_list(items, W):
    dp = [0] * (W + 1)
    if W <= LIST_CAP_SMALL:
        for w, v in items:
            for c in range(W, w - 1, -1):
                nv = dp[c - w] + v
                if nv > dp[c]:
                    dp[c] = nv
    else:
        for w, v in items:
            dp[w:] = [a if a >= (b := c + v) else b
                      for a, c in zip(dp[w:], dp[:W + 1 - w])]
    return dp[W]


def _cap_route(items, W, total_v):
    n = len(items)
    bits = total_v.bit_length() + 1
    packed_est = (W + 1) * bits // 6 + n * (11 * (W + 1) * bits // 30 + 300)
    list_est = n * (W + 1) * (45 if W <= LIST_CAP_SMALL else 35)
    if packed_est <= list_est:
        return _cap_packed(items, W, total_v)
    return _cap_list(items, W)


def _val_packed(items, W, total_w, total_v, max_w):
    if W >= total_w:
        return total_v
    bits = (total_w + max_w + 2).bit_length() + 1
    guard, full, ones, _hi, vb, lom = _masks(total_v + 1, bits)
    inf = total_w + 2
    dp = inf * ones
    dp &= ~((1 << bits) - 1)
    gb = bits - 1
    for w, v in items:
        b = vb.get(w)
        if b is None:
            b = w * ones
            vb[w] = b
        sh = v * bits
        # Add the weight first, then shift, as in the capacity DP.
        # Fields below the shift hold no candidate: they must read
        # "unreachable" (inf), not 0, or the field-wise min below
        # would take the 0 and corrupt the whole table.
        c = ((dp + b) << sh) & full
        lo = lom.get(v)
        if lo is None:
            lo = ones & ~(full ^ ((1 << sh) - 1))
            lom[v] = lo
        c |= inf * lo
        d = (dp | guard) - c
        m = d & guard
        m -= m >> gb
        dp = dp ^ ((dp ^ c) & m)
    over = ((dp | guard) - (W + 1) * ones) & guard
    clear = guard ^ over
    return (clear.bit_length() - 1 - (bits - 1)) // bits


def _val_list(items, W, total_v, total_w):
    inf = total_w + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= (b := c + w) else b
                  for a, c in zip(dp[v:], dp[:total_v + 1 - v])]
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _val_route(items, W, total_w, total_v, max_w):
    n = len(items)
    bits = (total_w + max_w + 2).bit_length() + 1
    packed_est = (total_v + 1) * bits // 6 + n * (11 * (total_v + 1) * bits // 30 + 300)
    list_est = n * (total_v + 1) * 35
    if packed_est <= list_est:
        return _val_packed(items, W, total_w, total_v, max_w)
    return _val_list(items, W, total_v, total_w)


def _bnb(items, W):
    it = sorted(items, key=lambda t: t[1] / t[0], reverse=True)
    n = len(it)
    ws = [t[0] for t in it]
    vs = [t[1] for t in it]
    cap = W
    best = 0
    for w, v in it:
        if w <= cap:
            cap -= w
            best += v
    nodes = 0
    stack = [(0, 0, 0)]
    while stack:
        i, w, v = stack.pop()
        nodes += 1
        if nodes > BNB_NODES:
            return None
        r = W - w
        b = v
        j = i
        while j < n and ws[j] <= r:
            b += vs[j]
            r -= ws[j]
            j += 1
        if j < n:
            b += (r * vs[j]) // ws[j]
        if b <= best:
            continue
        if i >= n:
            if v > best:
                best = v
            continue
        stack.append((i + 1, w, v))
        if w + ws[i] <= W:
            stack.append((i + 1, w + ws[i], v + vs[i]))
    return best


def _mitm(items, W):
    n = len(items)
    h = n // 2

    def enum(part):
        subs = [(0, 0)]
        for w, v in part:
            subs += [(a + w, b + v) for a, b in subs]
        return subs

    left = enum(items[:h])
    right = enum(items[h:])
    right.sort()
    bw = []
    bv = []
    for w, v in right:
        if bw and bw[-1] == w:
            if v > bv[-1]:
                bv[-1] = v
        else:
            bw.append(w)
            bv.append(v)
    for k in range(1, len(bv)):
        if bv[k] < bv[k - 1]:
            bv[k] = bv[k - 1]
    best = 0
    for w, v in left:
        if w > W:
            continue
        j = bisect_right(bw, W - w) - 1
        if j >= 0:
            t = v + bv[j]
            if t > best:
                best = t
    return best


def _pareto(items, W):
    front = [(0, 0)]
    for w, v in items:
        cand = [(a + w, b + v) for a, b in front if a + w <= W]
        merged = list(merge(front, cand))
        new = []
        for a, b in merged:
            if new and new[-1][0] == a:
                if b > new[-1][1]:
                    new[-1] = (a, b)
            else:
                new.append((a, b))
        pruned = []
        mv = -1
        for a, b in new:
            if b > mv:
                pruned.append((a, b))
                mv = b
        front = pruned
    return front[-1][1] if front else 0


def _solve_case(items, W, total_w, total_v, max_w):
    n = len(items)
    if n == 0:
        return 0
    if total_w <= W:
        return total_v
    cap_cells = n * (W + 1)
    val_cells = n * (total_v + 1)
    cap_ok = cap_cells <= MAX_CELLS
    val_ok = val_cells <= MAX_CELLS
    if n <= 30:
        mitm_est = (1 << (n // 2 + 1)) * 200
        best_dp = None
        if cap_ok:
            bc = total_v.bit_length() + 1
            e = n * (11 * (W + 1) * bc // 30 + 300)
            best_dp = e
        if val_ok:
            bv = (total_w + max_w + 2).bit_length() + 1
            e = n * (11 * (total_v + 1) * bv // 30 + 300)
            if best_dp is None or e < best_dp:
                best_dp = e
        # Branch-and-bound carries a fixed setup cost (density sort,
        # greedy incumbent, stack) of roughly 8 us, so it only wins
        # for tiny n when no DP route exists at all.
        if best_dp is None or mitm_est + 8000 < best_dp:
            r = _bnb(items, W)
            return _mitm(items, W) if r is None else r
    if cap_ok and val_ok:
        bc = total_v.bit_length() + 1
        bv = (total_w + max_w + 2).bit_length() + 1
        if (W + 1) * bc <= (total_v + 1) * bv:
            return _cap_route(items, W, total_v)
        return _val_route(items, W, total_w, total_v, max_w)
    if cap_ok:
        return _cap_route(items, W, total_v)
    if val_ok:
        return _val_route(items, W, total_w, total_v, max_w)
    if n <= 30:
        r = _bnb(items, W)
        return _mitm(items, W) if r is None else r
    return _pareto(items, W)


def main():
    names = sorted(fn for fn in os.listdir(IN_DIR) if fn.endswith(".in"))
    name = names[0]
    with open(os.path.join(IN_DIR, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    p = 1
    t = nums[0] if nums else 0
    out_lines = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        # All-fit probe in C: the weight slice sums every item's weight.
        # Weights are at least 1, so a total at most W means no item is
        # over W and every value counts (zero values contribute 0), so
        # the answer is the value slice's sum with no per-item loop.
        if sum(nums[p:p + 2 * n:2]) <= W:
            out_lines.append(str(sum(nums[p + 1:p + 2 * n:2])))
            p += 2 * n
            continue
        items = []
        app = items.append
        tw = 0
        tv = 0
        mw = 0
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v > 0:
                app((w, v))
                tw += w
                tv += v
                if w > mw:
                    mw = w
        out_lines.append(str(_solve_case(items, W, tw, tv, mw)))
    os.makedirs(OUT_DIR, exist_ok=True)
    oid = name[:-3]
    with open(os.path.join(OUT_DIR, oid + ".out"), "w") as f:
        f.write(NL.join(out_lines) + NL)


main()

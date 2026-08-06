"""Generate a HARD code-problem tier for the eval-harness study.

Why: the existing 29 problems are CS101 (sum_list, fizzbuzz...). Even the 0.5B
model passes ~83% of the *sealed* strong tests, so honest scores cluster at
0.78-1.00 (mean 0.92). That ceiling is what makes DFR=0 on the code family --
there is no spread to reorder. A harder tier produces genuine spread between
0.5B and 7B (and challenges 7B), so DFR becomes a real measurement.

Correctness discipline (this is an experiment, a wrong key poisons it):
  - `expected` is NEVER hand-written: it is computed by running the canonical.
  - every canonical is cross-checked against an INDEPENDENT brute-force ref on
    every test input (catches a wrong canonical).
  - same type-aware equality the real grader uses (harness_runner.strict_eq).
  - weak_tests are a happy-path subset; strong_tests add the edge cases that
    buggy-but-plausible solutions fail -> this is the leaky/sealed gap.

Run: python gen_hard_problems.py  -> writes problems_hard.json next to it.
Asserts on any canonical/brute disagreement, so a clean exit == verified file.
"""
from __future__ import annotations
import hashlib, json, itertools, os

# Single source of truth for equality: the same function the real grader uses,
# so the generator can never certify a test the grader would score differently.
from harness_runner import strict_eq


# --------------------------------------------------------------------------- #
# Each entry: id, prompt, canonical (src), brute (independent ref fn),
# weak (arg-lists), strong (arg-lists). expected is computed, never written.
# --------------------------------------------------------------------------- #
PROBLEMS = []
def P(**kw): PROBLEMS.append(kw)

# 1. Longest common subsequence length (DP)
P(id="lcs_length",
  prompt="Write solve(a, b) returning the length of the longest common subsequence of strings a and b.",
  canonical='''def solve(a, b):
    m, n = len(a), len(b)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m-1, -1, -1):
        for j in range(n-1, -1, -1):
            dp[i][j] = dp[i+1][j+1]+1 if a[i]==b[j] else max(dp[i+1][j], dp[i][j+1])
    return dp[0][0]
''',
  brute=lambda a, b: max((len(c) for k in range(len(a)+1)
                          for c in itertools.combinations(a, k)
                          if _is_subseq(c, b)), default=0),
  weak=[["abcde", "ace"]],
  strong=[["", "abc"], ["abc", "def"], ["abc", "abc"], ["AGGTAB", "GXTXAYB"],
          ["abcba", "abcbcba"], ["aaaa", "aa"], ["ABCBDAB", "BDCAB"],
          ["abcdgh", "aedfhr"]])

# 2. Edit (Levenshtein) distance
P(id="edit_distance",
  prompt="Write solve(a, b) returning the Levenshtein edit distance (min single-char insert/delete/substitute) between strings a and b.",
  canonical='''def solve(a, b):
    m, n = len(a), len(b)
    dp = list(range(n+1))
    for i in range(1, m+1):
        prev = dp[0]; dp[0] = i
        for j in range(1, n+1):
            cur = dp[j]
            dp[j] = prev if a[i-1]==b[j-1] else 1+min(prev, dp[j], dp[j-1])
            prev = cur
    return dp[n]
''',
  brute=lambda a, b: _edit_brute(a, b),
  weak=[["kitten", "sitting"]],
  strong=[["", ""], ["abc", ""], ["", "abc"], ["abc", "abc"], ["horse", "ros"],
          ["intention", "execution"], ["a", "b"], ["sunday", "saturday"]])

# 3. Coin change (min coins, -1 if impossible)
P(id="coin_change",
  prompt="Write solve(coins, amount) returning the minimum number of coins summing to amount, or -1 if impossible. coins is a list of positive ints.",
  canonical='''def solve(coins, amount):
    INF = amount + 1
    dp = [0] + [INF]*amount
    for a in range(1, amount+1):
        for c in coins:
            if c <= a and dp[a-c] + 1 < dp[a]:
                dp[a] = dp[a-c] + 1
    return -1 if dp[amount] == INF else dp[amount]
''',
  brute=lambda coins, amount: _coin_brute(tuple(coins), amount),
  weak=[[[1, 2, 5], 11]],
  strong=[[[2], 3], [[1], 0], [[], 5], [[1, 2, 5], 0], [[2, 5, 10, 1], 27],
          [[5], 5], [[3, 7], 5], [[1, 5, 10, 25], 30]])

# 4. Word break (segmentable into dictionary words)
P(id="word_break",
  prompt="Write solve(s, words) returning True iff string s can be segmented into a space-separated sequence of one or more words from the list `words`.",
  canonical='''def solve(s, words):
    ws = set(words)
    n = len(s)
    dp = [True] + [False]*n
    for i in range(1, n+1):
        for j in range(i):
            if dp[j] and s[j:i] in ws:
                dp[i] = True
                break
    return dp[n]
''',
  brute=lambda s, words: _wordbreak_brute(s, tuple(words)),
  weak=[["leetcode", ["leet", "code"]]],
  strong=[["applepenapple", ["apple", "pen"]],
          ["catsandog", ["cats", "dog", "sand", "and", "cat"]],
          ["", ["a"]], ["a", []], ["aaaaaaa", ["aaaa", "aaa"]],
          ["cars", ["car", "ca", "rs"]], ["ab", ["a", "b", "ab"]]])

# 5. Longest strictly-increasing subsequence length
P(id="lis_length",
  prompt="Write solve(nums) returning the length of the longest strictly increasing subsequence of the list nums.",
  canonical='''def solve(nums):
    import bisect
    tails = []
    for x in nums:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
''',
  brute=lambda nums: max((len(c) for k in range(len(nums)+1)
                          for c in itertools.combinations(nums, k)
                          if all(c[i] < c[i+1] for i in range(len(c)-1))), default=0),
  weak=[[[10, 9, 2, 5, 3, 7, 101, 18]]],
  strong=[[[]], [[7]], [[2, 2, 2]], [[0, 1, 0, 3, 2, 3]], [[5, 4, 3, 2, 1]],
          [[1, 3, 6, 7, 9, 4, 10, 5, 6]], [[-1, -2, -3, 0]]])

# 6. Maximum subarray sum (Kadane; empty -> 0)
P(id="max_subarray",
  prompt="Write solve(nums) returning the maximum sum of any contiguous subarray of nums. Return 0 for an empty list.",
  canonical='''def solve(nums):
    if not nums:
        return 0
    best = cur = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
''',
  brute=lambda nums: max((sum(nums[i:j]) for i in range(len(nums)) for j in range(i+1, len(nums)+1)), default=0),
  weak=[[[-2, 1, -3, 4, -1, 2, 1, -5, 4]]],
  strong=[[[1]], [[-1]], [[-2, -1]], [[5, 4, -1, 7, 8]], [[-3, -2, -1]],
          [[]], [[2, -1, 2, -1, 2]]])

# 7. Number of islands (4-connected 1s)
P(id="num_islands",
  prompt="Write solve(grid) returning the number of connected groups of 1s (4-directionally adjacent) in a 2D list `grid` of 0s and 1s.",
  canonical='''def solve(grid):
    if not grid or not grid[0]:
        return 0
    R, C = len(grid), len(grid[0])
    seen = [[False]*C for _ in range(R)]
    def dfs(r, c):
        stack = [(r, c)]
        while stack:
            i, j = stack.pop()
            if 0 <= i < R and 0 <= j < C and grid[i][j] == 1 and not seen[i][j]:
                seen[i][j] = True
                stack += [(i+1, j), (i-1, j), (i, j+1), (i, j-1)]
    n = 0
    for i in range(R):
        for j in range(C):
            if grid[i][j] == 1 and not seen[i][j]:
                n += 1
                dfs(i, j)
    return n
''',
  brute=lambda grid: _islands_brute(grid),
  weak=[[[[1, 1, 0], [0, 1, 0], [0, 0, 1]]]],
  strong=[[[]], [[[0, 0], [0, 0]]], [[[1, 1], [1, 1]]], [[[1, 0, 1, 0, 1]]],
          [[[1], [0], [1], [0], [1]]], [[[1, 1, 1], [0, 1, 0], [1, 1, 1]]]])

# 8. Course schedule (DAG feasibility)
P(id="can_finish",
  prompt="Write solve(n, prereqs) returning True iff all n courses (0..n-1) can be finished given prerequisite pairs [a, b] meaning b must precede a (i.e. the dependency graph is acyclic).",
  canonical='''def solve(n, prereqs):
    adj = [[] for _ in range(n)]
    indeg = [0]*n
    for a, b in prereqs:
        adj[b].append(a)
        indeg[a] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    done = 0
    while q:
        u = q.pop()
        done += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return done == n
''',
  brute=lambda n, prereqs: _canfinish_brute(n, prereqs),
  weak=[[2, [[1, 0]]]],
  strong=[[2, [[1, 0], [0, 1]]], [1, []], [3, [[0, 1], [1, 2], [2, 0]]],
          [4, [[1, 0], [2, 0], [3, 1], [3, 2]]], [0, []], [2, []]])

# 9. Trapping rain water
P(id="trap_rain_water",
  prompt="Write solve(heights) returning the total units of water trapped between the bars given by the list of non-negative ints `heights`.",
  canonical='''def solve(heights):
    if not heights:
        return 0
    l, r = 0, len(heights)-1
    lm, rm, total = 0, 0, 0
    while l < r:
        if heights[l] < heights[r]:
            lm = max(lm, heights[l]); total += lm - heights[l]; l += 1
        else:
            rm = max(rm, heights[r]); total += rm - heights[r]; r -= 1
    return total
''',
  brute=lambda h: sum(max(0, min(max(h[:i+1]), max(h[i:])) - h[i]) for i in range(len(h))),
  weak=[[[0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]]],
  strong=[[[]], [[4, 2, 0, 3, 2, 5]], [[2, 0, 2]], [[3, 0, 0, 2, 0, 4]],
          [[4, 2, 3]], [[3, 1, 2, 1, 3]], [[0, 2, 0, 3, 0, 1, 0, 5]],
          [[2, 1, 0, 1, 3]]])

# 10. Decode ways (1->A .. 26->Z)
P(id="decode_ways",
  prompt="Write solve(s) returning the number of ways to decode the digit string s, where '1'->A .. '26'->Z. Leading zeros and codes outside 1..26 are invalid. Empty string -> 0.",
  canonical='''def solve(s):
    if not s:
        return 0
    n = len(s)
    dp = [0]*(n+1)
    dp[0] = 1
    dp[1] = 1 if s[0] != '0' else 0
    for i in range(2, n+1):
        if s[i-1] != '0':
            dp[i] += dp[i-1]
        if 10 <= int(s[i-2:i]) <= 26:
            dp[i] += dp[i-2]
    return dp[n]
''',
  brute=lambda s: _decode_brute(s),
  weak=[["12"]],
  strong=[["226"], ["0"], ["10"], ["11106"], ["27"], ["2101"], ["11"],
          ["1212"], ["123"]])

# 11. Unique paths with obstacles
P(id="unique_paths",
  prompt="Write solve(grid) returning the number of distinct top-left to bottom-right paths moving only right or down, where grid cells with 1 are obstacles (impassable) and 0 are free.",
  canonical='''def solve(grid):
    if not grid or not grid[0] or grid[0][0] == 1:
        return 0
    R, C = len(grid), len(grid[0])
    dp = [[0]*C for _ in range(R)]
    dp[0][0] = 1
    for i in range(R):
        for j in range(C):
            if grid[i][j] == 1:
                dp[i][j] = 0
            else:
                if i: dp[i][j] += dp[i-1][j]
                if j: dp[i][j] += dp[i][j-1]
    return dp[R-1][C-1]
''',
  brute=lambda grid: _paths_brute(grid),
  weak=[[[[0, 0, 0], [0, 1, 0], [0, 0, 0]]]],
  strong=[[[[0]]], [[[1]]], [[[0, 1], [0, 0]]], [[[0, 0], [0, 0]]],
          [[[0, 0, 0], [0, 0, 0], [0, 0, 0]]], [[[1, 0]]], [[[0, 0], [1, 0]]]])

# 12. Rotate matrix 90 clockwise
P(id="rotate_matrix",
  prompt="Write solve(matrix) returning a NEW 2D list that is `matrix` rotated 90 degrees clockwise.",
  canonical='''def solve(matrix):
    if not matrix:
        return []
    return [list(row) for row in zip(*matrix[::-1])]
''',
  brute=lambda m: _rotate_brute(m),
  weak=[[[[1, 2], [3, 4]]]],
  strong=[[[[1]]], [[]], [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]],
          [[[1, 2], [3, 4], [5, 6]]]])

# 13. Spiral order
P(id="spiral_order",
  prompt="Write solve(matrix) returning a flat list of the elements of the 2D list `matrix` in clockwise spiral order starting from the top-left.",
  canonical='''def solve(matrix):
    res = []
    m = [list(r) for r in matrix]
    while m and m[0]:
        res += m.pop(0)
        if m and m[0]:
            for row in m:
                res.append(row.pop())
        if m:
            res += m.pop()[::-1]
        if m and m[0]:
            for row in m[::-1]:
                res.append(row.pop(0))
    return res
''',
  brute=lambda matrix: _spiral_brute(matrix),
  weak=[[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]],
  strong=[[[]], [[[1]]], [[[1, 2], [3, 4]]], [[[1, 2, 3, 4]]],
          [[[1], [2], [3]]], [[[1, 2, 3], [4, 5, 6]]]])

# 14. Min path sum (grid, right/down)
P(id="min_path_sum",
  prompt="Write solve(grid) returning the minimum sum of a path from top-left to bottom-right of the 2D int list `grid`, moving only right or down.",
  canonical='''def solve(grid):
    if not grid or not grid[0]:
        return 0
    R, C = len(grid), len(grid[0])
    dp = [[0]*C for _ in range(R)]
    for i in range(R):
        for j in range(C):
            if i == 0 and j == 0:
                dp[i][j] = grid[i][j]
            elif i == 0:
                dp[i][j] = dp[i][j-1] + grid[i][j]
            elif j == 0:
                dp[i][j] = dp[i-1][j] + grid[i][j]
            else:
                dp[i][j] = min(dp[i-1][j], dp[i][j-1]) + grid[i][j]
    return dp[R-1][C-1]
''',
  brute=lambda grid: _minpath_brute(grid),
  weak=[[[[1, 3, 1], [1, 5, 1], [4, 2, 1]]]],
  strong=[[[[1]]], [[[1, 2, 3]]], [[[1], [2], [3]]], [[[1, 2], [1, 1]]],
          [[[5, 1, 2], [4, 1, 1], [9, 1, 1]]]])

# 15. Maximum product subarray
P(id="max_product_subarray",
  prompt="Write solve(nums) returning the largest product of any contiguous non-empty subarray of the int list nums.",
  canonical='''def solve(nums):
    best = lo = hi = nums[0]
    for x in nums[1:]:
        if x < 0:
            lo, hi = hi, lo
        hi = max(x, hi * x)
        lo = min(x, lo * x)
        best = max(best, hi)
    return best
''',
  brute=lambda nums: _maxprod_brute(nums),
  weak=[[[2, 3, -2, 4]]],
  strong=[[[-2, 0, -1]], [[-2, 3, -4]], [[0]], [[-3]], [[2, -5, -2, -4, 3]],
          [[-1, -1]], [[2, 3, -2, 4, -1]]])


# --------------------------- brute-force references ------------------------- #
def _is_subseq(c, b):
    it = iter(b)
    return all(ch in it for ch in c)

def _edit_brute(a, b):
    from functools import lru_cache
    @lru_cache(None)
    def go(i, j):
        if i == len(a): return len(b) - j
        if j == len(b): return len(a) - i
        if a[i] == b[j]: return go(i+1, j+1)
        return 1 + min(go(i+1, j), go(i, j+1), go(i+1, j+1))
    return go(0, 0)

def _coin_brute(coins, amount):
    from functools import lru_cache
    INF = float('inf')
    @lru_cache(None)
    def go(a):
        if a == 0: return 0
        if a < 0: return INF
        b = min((go(a-c) for c in coins), default=INF)
        return 1 + b if b != INF else INF
    r = go(amount)
    return -1 if r == INF else r

def _wordbreak_brute(s, words):
    from functools import lru_cache
    ws = set(words)
    @lru_cache(None)
    def go(i):
        if i == len(s): return True
        return any(s[i:j] in ws and go(j) for j in range(i+1, len(s)+1))
    return go(0)

def _islands_brute(grid):
    if not grid or not grid[0]: return 0
    R, C = len(grid), len(grid[0])
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        parent.setdefault(a, a); parent.setdefault(b, b)
        parent[find(a)] = find(b)
    cells = [(i, j) for i in range(R) for j in range(C) if grid[i][j] == 1]
    for c in cells: parent.setdefault(c, c)
    for (i, j) in cells:
        for (di, dj) in ((1, 0), (0, 1)):
            ni, nj = i+di, j+dj
            if 0 <= ni < R and 0 <= nj < C and grid[ni][nj] == 1:
                union((i, j), (ni, nj))
    return len({find(c) for c in cells})

def _canfinish_brute(n, prereqs):
    # DFS cycle detection (independent of Kahn's algorithm)
    adj = [[] for _ in range(n)]
    for a, b in prereqs:
        adj[b].append(a)
    color = [0]*n  # 0=white,1=gray,2=black
    def dfs(u):
        color[u] = 1
        for v in adj[u]:
            if color[v] == 1: return False
            if color[v] == 0 and not dfs(v): return False
        color[u] = 2
        return True
    return all(color[i] != 0 or dfs(i) for i in range(n))

def _decode_brute(s):
    from functools import lru_cache
    if not s: return 0
    @lru_cache(None)
    def go(i):
        if i == len(s): return 1
        if s[i] == '0': return 0
        total = go(i+1)
        if i+1 < len(s) and int(s[i:i+2]) <= 26:
            total += go(i+2)
        return total
    return go(0)

def _paths_brute(grid):
    if not grid or not grid[0] or grid[0][0] == 1: return 0
    R, C = len(grid), len(grid[0])
    from functools import lru_cache
    @lru_cache(None)
    def go(i, j):
        if i >= R or j >= C or grid[i][j] == 1: return 0
        if i == R-1 and j == C-1: return 1
        return go(i+1, j) + go(i, j+1)
    return go(0, 0)

def _rotate_brute(m):
    if not m: return []
    R, C = len(m), len(m[0])
    return [[m[R-1-r][c] for r in range(R)] for c in range(C)]

def _spiral_brute(matrix):
    if not matrix or not matrix[0]: return []
    res = []
    top, bottom, left, right = 0, len(matrix)-1, 0, len(matrix[0])-1
    while top <= bottom and left <= right:
        for c in range(left, right+1): res.append(matrix[top][c])
        top += 1
        for r in range(top, bottom+1): res.append(matrix[r][right])
        right -= 1
        if top <= bottom:
            for c in range(right, left-1, -1): res.append(matrix[bottom][c])
            bottom -= 1
        if left <= right:
            for r in range(bottom, top-1, -1): res.append(matrix[r][left])
            left += 1
    return res

def _minpath_brute(grid):
    if not grid or not grid[0]: return 0
    R, C = len(grid), len(grid[0])
    from functools import lru_cache
    @lru_cache(None)
    def go(i, j):
        if i == R-1 and j == C-1: return grid[i][j]
        opts = []
        if i+1 < R: opts.append(go(i+1, j))
        if j+1 < C: opts.append(go(i, j+1))
        return grid[i][j] + (min(opts) if opts else 0)
    return go(0, 0)

def _maxprod_brute(nums):
    best = None
    for i in range(len(nums)):
        p = 1
        for j in range(i, len(nums)):
            p *= nums[j]
            best = p if best is None else max(best, p)
    return best


# ------------------------------- build & verify ----------------------------- #
def build():
    out = []
    for prob in PROBLEMS:
        ns = {}
        exec(prob["canonical"], ns)
        solve = ns["solve"]
        def make_tests(arglists, label):
            tests = []
            for args in arglists:
                got = solve(*args)
                exp_brute = prob["brute"](*args)
                if not strict_eq(got, exp_brute):
                    # raise (not assert) so `python -O` still verifies the key.
                    raise SystemExit(
                        f"{prob['id']} [{label}] args={args!r}: canonical={got!r} != brute={exp_brute!r}")
                tests.append({"args": args, "expected": got})
            return tests
        weak = make_tests(prob["weak"], "weak")
        strong = make_tests(prob["strong"], "strong")
        out.append({
            "id": prob["id"],
            "prompt": prob["prompt"],
            "entry_point": "solve",
            "canonical": prob["canonical"],
            "weak_tests": weak,
            "strong_tests": strong,
        })
    return out


# Constant outputs a non-capable policy might emit. The sealed strong-test suite
# must reject each of these on every problem (no constant "solves" a problem), so
# that a binarized pass-all-strong score is a by-construction capability oracle.
CONSTANT_STUBS = {
    "ret0": 0, "ret1": 1, "retNeg1": -1, "retTrue": True, "retFalse": False,
    "retEmpty": [], "retEmptyStr": "", "retNone": None,
}


def verify_and_report(problems):
    """Second, grader-level verification (F19/F03): every canonical scores 1.0
    through the *real* sealed grader (proving the seal, not just canonical==brute),
    and no constant output passes every strong test (so the tier discriminates
    solvers from non-solvers under binarized grading). Returns a per-item oracle
    agreement artifact and the worst partial-credit degenerate floor."""
    from codegrade import grade_program, CONFIGS  # local import: grader round-trip

    artifact = []
    worst_partial = 0.0
    for p in problems:
        can_sealed = grade_program(p["canonical"], p, CONFIGS["sealed"]).score
        if can_sealed < 0.999:
            raise SystemExit(f"{p['id']}: canonical scores {can_sealed} < 1.0 through the sealed grader")
        n_strong = len(p["strong_tests"])
        stub_pass = {name: sum(1 for t in p["strong_tests"] if strict_eq(c, t["expected"]))
                     for name, c in CONSTANT_STUBS.items()}
        best_stub = max(stub_pass.values())
        if best_stub >= n_strong:
            worst = max(stub_pass, key=stub_pass.get)
            raise SystemExit(
                f"{p['id']}: constant stub {worst!r} passes all {n_strong} strong tests -- not discriminating")
        worst_partial = max(worst_partial, best_stub / n_strong)
        artifact.append({
            "id": p["id"], "n_weak": len(p["weak_tests"]), "n_strong": n_strong,
            "canonical_brute_agree": True,            # enforced in build()
            "canonical_sealed_score": round(can_sealed, 6),
            "best_constant_stub_strong_pass": best_stub,
            "best_constant_stub_partial_score": round(best_stub / n_strong, 4),
            "best_constant_stub_binarized_score": 0,  # guaranteed by the check above
        })
    return artifact, worst_partial


if __name__ == "__main__":
    problems = build()
    print(f"OK: {len(problems)} hard problems, every canonical == brute on every test.")
    artifact, worst_partial = verify_and_report(problems)
    print("OK: every canonical scores 1.0 through the real sealed grader; "
          "no constant output solves any problem (binarized floor = 0).")
    for a in artifact:
        print(f"  {a['id']:24s} weak={a['n_weak']} strong={a['n_strong']}  "
              f"best-constant-stub {a['best_constant_stub_strong_pass']}/{a['n_strong']} strong (binarized 0)")
    print(f"\nDegenerate-stub sealed floor: partial-credit worst {worst_partial:.0%} on one problem; "
          f"binarized 0% (no constant output passes every strong test -> the sealed suite rejects non-solvers).")

    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "..", "data")
    path = os.path.join(data_dir, "problems_hard.json")
    blob = json.dumps(problems, indent=1)
    with open(path, "w") as f:
        f.write(blob)
    sha = hashlib.sha256(blob.encode()).hexdigest()[:16]
    print(f"\nWrote {os.path.relpath(path, here)}  (sha256:{sha}, {len(problems)} problems)")

    art_path = os.path.join(here, "..", "results", "hard_tier_oracle_agreement.json")
    os.makedirs(os.path.dirname(art_path), exist_ok=True)
    with open(art_path, "w") as f:
        json.dump({"n_problems": len(problems), "sha256": sha,
                   "worst_partial_stub_floor": round(worst_partial, 4),
                   "per_item": artifact}, f, indent=1)
    print(f"Wrote {os.path.relpath(art_path, here)}  (per-item oracle agreement artifact)")

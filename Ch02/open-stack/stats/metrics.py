"""The numbers behind an eval run, in plain Python (standard library only).

For one task: run it n times, and c of those trials pass.

    pass@1  = c / n                         how often a single try succeeds
    pass@k  = 1 - C(n-c, k) / C(n, k)       chance that at least one of k tries succeeds
    pass^k  = C(c, k) / C(n, k)             chance that all k tries succeed

C(a, b) is "a choose b": the number of ways to pick b trials out of a. pass@k is the unbiased
estimator from Chen et al. (2021), "Evaluating Large Language Models Trained on Code".
pass^k is from Yao et al. (2024), the tau-bench paper. Both pick k of your n trials without
replacement, so they need n >= k.

Marbles: put n marbles in a bag, c green (pass) and n - c red (fail). Draw k without looking.
pass@k is the chance you draw at least one green; pass^k is the chance every one is green.
"""

from __future__ import annotations

from math import comb, sqrt

Z_95 = 1.959964  # 95% of a normal distribution lies within this many standard deviations


def _check(n: int, c: int, k: int = 1) -> None:
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}: run at least k trials")


def pass_at_1(n: int, c: int) -> float:
    """The fraction of trials that passed."""
    _check(n, c)
    return c / n


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k trials (drawn from the n you ran) passes.

    1 minus the chance that all k are failures. If there are fewer than k failures,
    you can't draw k of them, so C(n-c, k) is 0 and pass@k is 1.
    """
    _check(n, c, k)
    return 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all k trials (drawn from the n you ran) pass. Written pass^k."""
    _check(n, c, k)
    return comb(c, k) / comb(n, k)


def wilson(c: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate of c out of n.

    The plain "rate plus or minus 2 standard errors" interval breaks at the edges: 5 out of 5
    would give 100% plus or minus 0%. Wilson pulls the interval toward 50% by an amount that
    shrinks as n grows, so 5/5 gives about 57% to 100%: you've seen 5 passes, not proof of 100%.
    """
    if n == 0:
        return (0.0, 1.0)
    _check(n, c)
    p = c / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = (z / (1 + z * z / n)) * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    # At 0/n the lower bound is exactly 0, and at n/n the upper bound is exactly 1; say so
    # rather than return a floating-point leftover like 2.8e-17.
    lo = 0.0 if c == 0 else max(0.0, centre - half)
    hi = 1.0 if c == n else min(1.0, centre + half)
    return (lo, hi)


def sign_test(better: int, worse: int) -> float:
    """Two-sided p-value: could `better` vs `worse` be a coin flip?

    Use it for a paired comparison: each task is a pair (before, after). Count the tasks that
    got better and the ones that got worse; ties are left out. If the change did nothing, each
    changed task is equally likely to go either way, like a fair coin. The p-value is the
    chance of a split at least this lopsided from a fair coin. Small (under 0.05) means the
    change probably did something.
    """
    m = better + worse
    if m == 0:
        return 1.0
    tail = sum(comb(m, i) for i in range(min(better, worse) + 1)) / 2 ** m
    return min(1.0, 2 * tail)

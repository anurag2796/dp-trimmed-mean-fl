"""Numerical checks for the order-statistic bounds and exact witnesses."""
from math import sqrt

import numpy as np

C = 1.0
RNG = np.random.default_rng(20261124)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def clipped(x):
    return x * (C / np.maximum(C, norm(x)))[..., None]


def trim_sum(x, k):
    n = x.shape[-2]
    return np.sort(x, axis=-2)[..., k : n-k, :].sum(axis=-2)


def replace_one():
    maximum = 0.0
    count = 0
    for n in range(3, 13):
        for k in range((n - 1) // 2 + 1):
            for dimension in range(1, 7):
                a = clipped(RNG.normal(size=(512, n, dimension)))
                b = a.copy()
                b[:, 0] = clipped(RNG.normal(size=(len(a), dimension)))
                change = norm(trim_sum(a, k) - trim_sum(b, k))
                maximum = max(maximum, change.max() / (2*C))
                count += len(a)
            a = np.array([-C]*k + [0.]*(n-2*k-1) + [C]*(k+1))[:, None]
            b = a.copy()
            b[-1] = -C
            assert norm(trim_sum(a, k)-trim_sum(b, k))/(n-2*k) == 2*C/(n-2*k)
    assert count >= 100_000 and maximum <= 1 + 1e-12
    print(f"Replace-one: {count:,} pairs, maximum normalized shift {maximum:.12f}; all A.3 witnesses exact.")


def add_remove():
    maximum = 0.0
    count = 0
    for n in range(2, 25):
        for k in range(1, n//2 + 1):
            for dimension in (1, 2, 4, 6):
                b = clipped(RNG.normal(size=(400, n + 1, dimension)))
                a = b[:, :-1]
                change = norm(trim_sum(a, k)-trim_sum(b, k))
                maximum = max(maximum, change.max()/(C*sqrt(2 - 1/(n-k+1))))
                count += len(a)
    assert count >= 200_000 and maximum <= 1 + 1e-12
    print(f"Add/remove: {count:,} pairs, maximum normalized shift {maximum:.12f}.")
    for n, k in ((4, 1), (6, 2), (20, 5), (10, 5)):
        a = np.zeros((n, 2*n))
        x = np.zeros((1, 2*n))
        x[:, :n] = C / sqrt(n)
        b = C*sqrt((n-k)/(n*(n-k+1)))
        for j in range(n):
            a[(j + np.arange(k)) % n, j] = x[0, j]
            a[(j + np.arange(n-k+1)) % n, n+j] = b
        assert np.allclose(norm(a), C) and np.isclose(norm(x)[0], C)
        shift = norm(trim_sum(np.vstack((a, x)), k) - trim_sum(a, k))
        bound = C*sqrt(2 - 1/(n-k+1))
        assert np.isclose(shift, bound, atol=1e-12, rtol=0)
        print(f"  n={n}, k={k}: shift={shift:.12f}, bound={bound:.12f}, all old norms={C:g}.")


def median():
    maxima = np.zeros(3)
    count = 0
    for n in range(2, 13):
        # The unchanged clients deliberately need not lie in the clipping ball.
        a = RNG.normal(size=(5_000, n, 6)) * 2
        a[:, 0] = clipped(a[:, 0])
        b = a.copy()
        b[:, 0] = clipped(RNG.normal(size=(len(a), 6)))
        lower = (n - 1) // 2
        change = np.sort(b, axis=1) - np.sort(a, axis=1)
        maxima[0] = max(maxima[0], norm(change[:, lower]).max()/(2*C))
        idx = 1 + n % 2
        maxima[idx] = max(maxima[idx], norm(change[:, [lower, n//2]].mean(axis=1)).max()/(C*idx))
        count += len(a)
    assert np.all(maxima <= 1 + 1e-12)
    a = np.array([-C, -C, C, C])
    b = np.array([C, -C, C, C])
    assert np.sort(b)[1] - np.sort(a)[1] == 2*C
    assert np.median(b) - np.median(a) == C
    print(f"Median: {count:,} pairs, max ratios (lower, even interp., odd)={maxima}; witnesses 2C and C.")


if __name__ == "__main__":
    replace_one()
    add_remove()
    median()

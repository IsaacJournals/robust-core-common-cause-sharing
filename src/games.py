"""Shared cooperative-game utilities: coalitions, Shapley value, least core, maximum excess."""
import itertools
import math
import numpy as np
from scipy.optimize import linprog


def coalitions(n):
    """All non-empty coalitions as bitmasks 1..2^n-1."""
    return list(range(1, 2 ** n))


def members(mask, n):
    return [i for i in range(n) if mask >> i & 1]


def member_matrix(n):
    """M[mask, i] = 1 if i in mask (row 0 is the empty set)."""
    M = np.zeros((2 ** n, n))
    for m in range(2 ** n):
        for i in range(n):
            if m >> i & 1:
                M[m, i] = 1.0
    return M


def max_excess(x, C, n):
    """max over proper non-empty S of x(S) - C(S); C indexed by bitmask (C[0] = 0)."""
    M = member_matrix(n)
    full = 2 ** n - 1
    ex = M[1:full] @ x - C[1:full]
    return float(ex.max())


def shapley(C, n):
    phi = np.zeros(n)
    fn = math.factorial(n)
    for i in range(n):
        for m in range(2 ** n):
            if m >> i & 1:
                continue
            s = bin(m).count("1")
            w = math.factorial(s) * math.factorial(n - s - 1) / fn
            phi[i] += w * (C[m | (1 << i)] - C[m])
    return phi


def least_core(C, n):
    """Return (epsilon*, allocation). min eps s.t. x(N)=C(N), x(S) <= C(S)+eps for proper S."""
    M = member_matrix(n)
    full = 2 ** n - 1
    A_ub = np.hstack([M[1:full], -np.ones((full - 1, 1))])
    b_ub = C[1:full]
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = [C[full]]
    c = np.zeros(n + 1)
    c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(None, None)] * (n + 1), method="highs")
    assert res.status == 0, res.message
    return float(res.x[-1]), res.x[:n]


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))

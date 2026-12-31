"""P33 model: performance sharing through a lossless common bus, beta-factor common-cause
failures with an uncertain beta, robust (worst-case) cost game and a preventive-maintenance stage.

Scenario arrays: s[w, i] surplus, d[w, i] shortage (one of them is zero), pi[i] penalty.
"""
import numpy as np
from games import member_matrix


def scenario_costs(s, d, pi):
    """c_S(w) for every coalition bitmask S (array [2^n, W]); greedy pooling by penalty."""
    W, n = s.shape
    order = np.argsort(-pi, kind="stable")
    out = np.zeros((2 ** n, W))
    for m in range(1, 2 ** n):
        mem = [i for i in order if m >> i & 1]
        U = s[:, mem].sum(axis=1)
        left = U.copy()
        saving = np.zeros(W)
        for i in mem:
            cov = np.minimum(d[:, i], left)
            saving += pi[i] * cov
            left -= cov
        out[m] = (d[:, mem] * pi[mem]).sum(axis=1) - saving
    return out


def dual_allocation(s, d, pi):
    """Per-scenario dual allocation x_i(w) of the grand coalition (array [W, n])."""
    W, n = s.shape
    order = np.argsort(-pi, kind="stable")
    left = s.sum(axis=1).copy()
    gamma = np.zeros(W)
    found = np.zeros(W, dtype=bool)
    for i in order:
        has = d[:, i] > 0
        cov = np.minimum(d[:, i], left)
        short = has & (cov < d[:, i] - 1e-12) & ~found
        gamma[short] = pi[i]
        found |= short
        left -= cov
    g = gamma[:, None]
    return np.minimum(pi[None, :], g) * d - g * s


# ---------------------------------------------------------------- exact test bed (two-state units)
def state_table(n):
    """All 2^n joint states; F[k, i] = 1 if unit i is failed in state k."""
    return np.array([[k >> i & 1 for i in range(n)] for k in range(2 ** n)], dtype=float)


def ccf_probs(q, group, beta, F):
    """Exact probabilities of the joint states under the beta-factor model with one group."""
    q = np.asarray(q, float)
    G = list(group)
    qcc = beta * q[G].min()
    qind = q.copy()
    qind[G] = (q[G] - qcc) / (1 - qcc)
    p_ind = np.prod(np.where(F == 1, qind, 1 - qind), axis=1)
    others = [j for j in range(len(q)) if j not in G]
    allG = np.all(F[:, G] == 1, axis=1)
    p_cc = allG * np.prod(np.where(F[:, others] == 1, q[others], 1 - q[others]), axis=1)
    p = (1 - qcc) * p_ind + qcc * p_cc
    return p / p.sum()


def testbed_states(cap, dem, F):
    """Surplus/shortage per state for one-unit owners: up -> cap-dem surplus, down -> dem shortage."""
    s = (1 - F) * (cap - dem)
    d = F * dem
    return s, d

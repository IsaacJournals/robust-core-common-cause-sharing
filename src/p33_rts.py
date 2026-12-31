"""P33 case study: RTS-96 area 1 (32 units, four owners, nine common-cause groups).
Monte Carlo with common random numbers across beta values and maintenance plans.
Writes results/rts_base.csv, results/rts_stress.csv, results/rts_allocations.csv."""
import csv
import sys
import numpy as np
from games import max_excess, shapley, least_core
from p33_model import scenario_costs, dual_allocation

# RTS-96 area 1 units (Grigg et al. 1999, Table 6 outage rates; bus from the 73-bus case)
UNITS = (
    [("U12", 12, 115)] * 5 + [("U20", 20, 101)] * 2 + [("U20", 20, 102)] * 2 +
    [("U50", 50, 122)] * 6 + [("U76", 76, 101)] * 2 + [("U76", 76, 102)] * 2 +
    [("U100", 100, 107)] * 3 + [("U155", 155, 115), ("U155", 155, 116)] +
    [("U155", 155, 123)] * 2 + [("U197", 197, 113)] * 3 + [("U350", 350, 123)] +
    [("U400", 400, 118), ("U400", 400, 121)]
)
FOR = {"U12": 0.02, "U20": 0.10, "U50": 0.01, "U76": 0.02, "U100": 0.04,
       "U155": 0.04, "U197": 0.05, "U350": 0.08, "U400": 0.12}
OWNER = {"U12": 0, "U20": 0, "U50": 0, "U76": 1, "U100": 1, "U155": 2, "U197": 2, "U350": 3, "U400": 3}
PEAK = 2850.0
NOWN = 4
SCEN = 20000


def setup():
    cap = np.array([u[1] for u in UNITS], float)
    q = np.array([FOR[u[0]] for u in UNITS])
    own = np.array([OWNER[u[0]] for u in UNITS])
    keys = {}
    for j, u in enumerate(UNITS):
        keys.setdefault((u[0], u[2]), []).append(j)
    groups = [g for g in keys.values() if len(g) >= 2]
    return cap, q, own, groups


def sample_states(q, groups, beta, U_ind, U_cc):
    """Failed[w, j] under the beta-factor model, common random numbers U_ind [W,J], U_cc [W,G]."""
    failed = np.zeros_like(U_ind, dtype=bool)
    qind = q.copy()
    ingroup = np.zeros(len(q), dtype=bool)
    for g_idx, g in enumerate(groups):
        qcc = beta * q[g].min()
        qind[g] = (q[g] - qcc) / (1 - qcc)
        ingroup[g] = True
        common = U_cc[:, g_idx] < qcc
        failed[:, g] |= common[:, None]
    failed |= U_ind < qind[None, :]
    return failed


def owner_states(failed, cap, own, load):
    avail = np.stack([((~failed) * cap)[:, own == i].sum(axis=1) for i in range(NOWN)], axis=1)
    s = np.maximum(avail - load, 0.0)
    d = np.maximum(load - avail, 0.0)
    return s, d


def evaluate(pi, lf, beta0, radius, grid_pts, mfrac, seed, rows_alloc=None, tag=""):
    cap, q, own, groups = setup()
    share = np.array([cap[own == i].sum() for i in range(NOWN)]) / cap.sum()
    load = PEAK * share * lf
    rng = np.random.default_rng(seed)
    U_ind = rng.random((SCEN, len(q)))
    U_cc = rng.random((SCEN, len(groups)))
    lo, hi = max(0.0, beta0 - radius), beta0 + radius
    grid = np.linspace(lo, hi, grid_pts) if radius > 0 else np.array([beta0])
    full = 2 ** NOWN - 1
    plans = [[k >> i & 1 for i in range(NOWN)] for k in range(2 ** NOWN)]

    def costs_for(plan):
        qa = q * (1 - 0.5 * np.array([plan[o] for o in own]))
        out = []
        for b in grid:
            fl = sample_states(qa, groups, b, U_ind, U_cc)
            s, d = owner_states(fl, cap, own, load)
            c = scenario_costs(s, d, pi)
            out.append((c, s, d))
        return out

    base = costs_for(plans[0])
    Cb = np.array([c.mean(axis=1) for c, _, _ in base])          # [B, 2^n]
    CR = Cb.max(axis=0); CR[0] = 0
    kN = int(np.argmax(Cb[:, full]))
    bstar = grid[kN]
    c_star, s_star, d_star = base[kN]
    xw = dual_allocation(s_star, d_star, pi)
    xR = xw.mean(axis=0)
    k0 = int(np.argmin(np.abs(grid - beta0)))
    c0, s0, d0 = base[k0]
    C0 = c0.mean(axis=1)
    xnom = dual_allocation(s0, d0, pi).mean(axis=0)
    xnom_r = xnom * CR[full] / C0[full]
    phi = shapley(CR, NOWN)
    epsR, _ = least_core(CR, NOWN)
    se_CR = c_star[full].std(ddof=1) / np.sqrt(SCEN)

    # maintenance
    m = mfrac * C0[[1 << i for i in range(NOWN)]]
    CRa, xRa = [], []
    for k, a in enumerate(plans):
        res = base if k == 0 else costs_for(a)
        cb = np.array([c.mean(axis=1) for c, _, _ in res])
        cr = cb.max(axis=0); cr[0] = 0
        kk = int(np.argmax(cb[:, full]))
        CRa.append(cr)
        xRa.append(dual_allocation(res[kk][1], res[kk][2], pi).mean(axis=0))
    CM = np.zeros(2 ** NOWN); best = np.zeros(2 ** NOWN, dtype=int)
    for S in range(1, 2 ** NOWN):
        v = [(sum(m[i] * a[i] for i in range(NOWN)) + CRa[k][S], k) for k, a in enumerate(plans) if not k & ~S]
        CM[S], best[S] = min(v)
    ks = best[full]; astar = np.array(plans[ks])
    mc = m * astar
    alone = np.array([CM[1 << i] for i in range(NOWN)])
    r1 = xRa[ks] + mc
    r2 = xRa[ks] + mc.sum() / NOWN
    r3 = xRa[ks] + mc.sum() * alone / alone.sum()
    epsM, xlc = least_core(CM, NOWN)
    plan_alone = "".join(str(plans[best[1 << i]][i]) for i in range(NOWN))

    if rows_alloc is not None:
        for i in range(NOWN):
            rows_alloc.append(dict(setting=tag, owner=i + 1, MW=cap[own == i].sum(), load=load[i], pi=pi[i],
                                   CR_alone=CR[1 << i], xR=xR[i], shapley=phi[i], xnom=xnom_r[i]))
    return dict(load_factor=lf, beta0=beta0, radius=radius, beta_star=bstar,
                C_nominal_N=C0[full], CR_N=CR[full], PoR=(CR[full] - C0[full]) / C0[full],
                se_CR_N=se_CR, se_rel=se_CR / CR[full], sum_alone=sum(CR[1 << i] for i in range(NOWN)),
                eps_R=epsR, exc_xR=max_excess(xR, CR, NOWN), exc_nominal=max_excess(xnom_r, CR, NOWN),
                exc_shapley=max_excess(phi, CR, NOWN),
                plan_coop="".join(str(x) for x in astar), plan_alone=plan_alone,
                eps_M=epsM, exc_rule1=max_excess(r1, CM, NOWN), exc_rule2=max_excess(r2, CM, NOWN),
                exc_rule3=max_excess(r3, CM, NOWN), exc_lcM=max_excess(xlc, CM, NOWN),
                pi="/".join(f"{p:g}" for p in pi))


def write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "../results"
    base_pi = np.array([4.0, 3.0, 2.0, 1.0])
    rows, alloc = [], []
    for lf in (1.0, 1.05):
        for rad in (0.0, 0.025, 0.05):
            rows.append(evaluate(base_pi, lf, 0.05, rad, 9, 0.30, seed=7, rows_alloc=alloc, tag=f"lf{lf}_r{rad}"))
            print(rows[-1]["load_factor"], rows[-1]["radius"], round(rows[-1]["CR_N"], 3), flush=True)
    write(rows, f"{out}/rts_base.csv"); write(alloc, f"{out}/rts_allocations.csv")
    srows = []
    pisets = [base_pi] + [np.where(np.arange(4) == j, 10.0, 1.0) for j in range(4)]
    for p in pisets:
        for lf in (1.05, 1.10):
            for b0, rad in ((0.05, 0.05), (0.10, 0.10)):
                srows.append(evaluate(p, lf, b0, rad, 9, 0.30, seed=11))
                print("stress", srows[-1]["pi"], lf, b0, round(srows[-1]["exc_nominal"], 3), flush=True)
    write(srows, f"{out}/rts_stress.csv")


if __name__ == "__main__":
    main()

"""P33 random test bed (1,002 instances, n = 5, exact over 32 joint states) and the 1,500-instance
maintenance-core sweep. Writes results/testbed_instances.csv, results/testbed_summary.csv,
results/sweep_instances.csv and results/sweep_summary.csv."""
import csv
import sys
import numpy as np
from games import max_excess, shapley, least_core, wilson
from p33_model import scenario_costs, dual_allocation, state_table, ccf_probs, testbed_states

FOR = [0.01, 0.02, 0.04, 0.05, 0.08, 0.10, 0.12]
TOL = 1e-7


def robust_over_grid(c, q, group, grid, F):
    """Return (C_R[S], beta*, p*) with C_R the max over the grid; p* = p(beta*) for N."""
    P = np.array([ccf_probs(q, group, b, F) for b in grid])      # [B, K]
    Cb = c @ P.T                                                # [2^n, B]
    CR = Cb.max(axis=1)
    CR[0] = 0.0
    kN = int(np.argmax(Cb[-1]))
    return CR, grid[kN], P[kN], Cb


def run_instance(rng, n, q_pool, radius, grid_pts, mfrac_rng, q_max=None, group_size=None):
    F = state_table(n)
    q = rng.choice(q_pool, size=n) if q_max is None else rng.uniform(0.01, q_max, size=n)
    cap = rng.uniform(20, 60, size=n)
    dem = cap * rng.uniform(0.6, 1.0, size=n)
    pi = rng.uniform(1, 5, size=n)
    gsz = group_size if group_size is not None else int(rng.integers(2, 4))
    group = sorted(rng.choice(n, size=gsz, replace=False).tolist())
    b0 = rng.uniform(0.05, 0.15)
    lo, hi = max(0.0, b0 - radius), b0 + radius
    grid = np.linspace(lo, hi, grid_pts)
    s, d = testbed_states(cap, dem, F)
    c = scenario_costs(s, d, pi)
    xw = dual_allocation(s, d, pi)
    full = 2 ** n - 1

    CR, bstar, pstar, Cb = robust_over_grid(c, q, group, grid, F)
    p0 = ccf_probs(q, group, b0, F)
    C0 = c @ p0
    xR = pstar @ xw
    xnom = p0 @ xw
    if C0[full] > 0:
        xnom_r = xnom * CR[full] / C0[full]
    else:
        xnom_r = xnom + (CR[full] - xnom.sum()) / n
    phi = shapley(CR, n)
    eps_R, _ = least_core(CR, n)
    por = (CR[full] - C0[full]) / C0[full] if C0[full] > 0 else float("nan")

    # maintenance stage
    m = rng.uniform(*mfrac_rng, size=n) * C0[[1 << i for i in range(n)]]
    plans = [[k >> i & 1 for i in range(n)] for k in range(2 ** n)]
    CRa, bsa, psa = [], [], []
    for a in plans:
        qa = q * (1 - 0.5 * np.array(a))
        cr, bs, ps, _ = robust_over_grid(c, qa, group, grid, F)
        CRa.append(cr); bsa.append(bs); psa.append(ps)
    CM = np.zeros(2 ** n)
    bestplan = np.zeros(2 ** n, dtype=int)
    for S in range(1, 2 ** n):
        best = np.inf
        for k, a in enumerate(plans):
            if k & ~S:
                continue
            v = sum(m[i] * a[i] for i in range(n)) + CRa[k][S]
            if v < best - 1e-12:
                best, bestplan[S] = v, k
        CM[S] = best
    kstar = bestplan[full]
    astar = np.array(plans[kstar])
    xRa = psa[kstar] @ xw
    mcost = m * astar
    rule1 = xRa + mcost
    rule2 = xRa + mcost.sum() / n
    alone = np.array([CM[1 << i] for i in range(n)])
    rule3 = xRa + mcost.sum() * alone / alone.sum()
    eps_M, xlc = least_core(CM, n)
    phiM = shapley(CM, n)
    alone_maint = sum(plans[bestplan[1 << i]][i] for i in range(n))
    maint_pays_alone = all(CRa[1 << i][1 << i] + m[i] < CRa[0][1 << i] for i in range(n))

    return dict(
        radius=radius, beta0=b0, beta_star=bstar, beta_lo=lo, beta_hi=hi,
        worst_at_hi=int(abs(bstar - hi) < 1e-12), worst_at_lo=int(abs(bstar - lo) < 1e-12),
        CR_N=CR[full], C0_N=C0[full], PoR=por,
        eps_R=eps_R, exc_xR=max_excess(xR, CR, n), eff_xR=abs(xR.sum() - CR[full]),
        exc_nom=max_excess(xnom_r, CR, n), exc_shap=max_excess(phi, CR, n),
        eps_M=eps_M, exc_rule1=max_excess(rule1, CM, n), exc_rule2=max_excess(rule2, CM, n),
        exc_rule3=max_excess(rule3, CM, n), exc_lcM=max_excess(xlc, CM, n),
        exc_shapM=max_excess(phiM, CM, n),
        n_maint_coop=int(astar.sum()), n_maint_alone=int(alone_maint),
        maint_pays_alone=int(maint_pays_alone))


def summarise(rows, keys_out, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "subset", "k", "n", "share", "wilson_lo", "wilson_hi", "value"])
        for label, subset, fn in keys_out:
            rr = [r for r in rows if subset(r)]
            if fn[0] == "share":
                k = sum(1 for r in rr if fn[1](r))
                lo, hi = wilson(k, len(rr))
                w.writerow([label, fn[2], k, len(rr), k / len(rr), lo, hi, ""])
            else:
                w.writerow([label, fn[2], "", len(rr), "", "", "", fn[1](rr)])


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "../results"
    rng = np.random.default_rng(303)
    radii = [0.02, 0.05, 0.10]
    rows = []
    for k in range(1002):
        r = run_instance(rng, 5, FOR, radii[k // 334], 11, (0.10, 0.40))
        r["instance"] = k
        rows.append(r)
    keys = list(rows[0].keys())
    with open(f"{out}/testbed_instances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    allr = lambda r: True
    items = [
        ("robust core empty", allr, ("share", lambda r: r["eps_R"] > TOL, "all")),
        ("x^R outside robust core", allr, ("share", lambda r: r["exc_xR"] > TOL, "all")),
        ("x^R efficiency error max", allr, ("value", lambda rr: max(r["eff_xR"] for r in rr), "all")),
        ("Shapley outside robust core", allr, ("share", lambda r: r["exc_shap"] > TOL, "all")),
        ("nominal dual outside robust core", allr, ("share", lambda r: r["exc_nom"] > TOL, "all")),
    ]
    for rad in radii:
        sub = (lambda rad: lambda r: r["radius"] == rad)(rad)
        items += [
            (f"nominal dual outside robust core r={rad}", sub, ("share", lambda r: r["exc_nom"] > TOL, f"r={rad}")),
            (f"Shapley outside robust core r={rad}", sub, ("share", lambda r: r["exc_shap"] > TOL, f"r={rad}")),
            (f"PoR mean r={rad}", sub, ("value", lambda rr: float(np.nanmean([r["PoR"] for r in rr])), f"r={rad}")),
            (f"PoR median r={rad}", sub, ("value", lambda rr: float(np.nanmedian([r["PoR"] for r in rr])), f"r={rad}")),
            (f"PoR max r={rad}", sub, ("value", lambda rr: float(np.nanmax([r["PoR"] for r in rr])), f"r={rad}")),
        ]
    items += [
        ("worst case at upper end of interval", allr, ("share", lambda r: r["worst_at_hi"] == 1, "all")),
        ("maintenance core empty", allr, ("share", lambda r: r["eps_M"] > TOL, "all")),
        ("rule (i) outside maintenance core", allr, ("share", lambda r: r["exc_rule1"] > TOL, "all")),
        ("rule (ii) outside maintenance core", allr, ("share", lambda r: r["exc_rule2"] > TOL, "all")),
        ("rule (iii) outside maintenance core", allr, ("share", lambda r: r["exc_rule3"] > TOL, "all")),
        ("least-core allocation outside maintenance core", allr, ("share", lambda r: r["exc_lcM"] > TOL, "all")),
        ("Shapley outside maintenance core", allr, ("share", lambda r: r["exc_shapM"] > TOL, "all")),
        ("maintenance pays for every owner alone", allr, ("share", lambda r: r["maint_pays_alone"] == 1, "all")),
        ("units maintained coop mean", allr, ("value", lambda rr: float(np.mean([r["n_maint_coop"] for r in rr])), "all")),
        ("units maintained alone mean", allr, ("value", lambda rr: float(np.mean([r["n_maint_alone"] for r in rr])), "all")),
    ]
    for j in range(4):
        items.append((f"coop maintains {j}{'+' if j == 3 else ''} units", allr,
                      ("share", (lambda j: (lambda r: r["n_maint_coop"] >= 3) if j == 3 else (lambda r: r["n_maint_coop"] == j))(j), "all")))
    summarise(rows, items, f"{out}/testbed_summary.csv")

    # sweep: 2-4 owners, q up to 0.3, group up to all owners, radius up to 0.2, m 5-150 %
    rng2 = np.random.default_rng(404)
    srows = []
    for k in range(1500):
        n = int(rng2.integers(2, 5))
        rad = float(rng2.uniform(0.0, 0.2))
        gs = int(rng2.integers(2, n + 1))
        r = run_instance(rng2, n, FOR, rad, 11, (0.05, 1.50), q_max=0.3, group_size=gs)
        r["instance"] = k; r["n"] = n
        srows.append(r)
    with open(f"{out}/sweep_instances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)
    sitems = [
        ("robust core empty", allr, ("share", lambda r: r["eps_R"] > TOL, "all")),
        ("x^R outside robust core", allr, ("share", lambda r: r["exc_xR"] > TOL, "all")),
        ("maintenance core empty", allr, ("share", lambda r: r["eps_M"] > TOL, "all")),
        ("largest maintenance least-core value", allr, ("value", lambda rr: max(r["eps_M"] for r in rr), "all")),
        ("worst case at upper end of interval", allr, ("share", lambda r: r["worst_at_hi"] == 1, "all")),
    ]
    summarise(srows, sitems, f"{out}/sweep_summary.csv")


if __name__ == "__main__":
    main()

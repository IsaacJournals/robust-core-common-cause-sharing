"""Write LaTeX tables for the P33 manuscript from the result CSVs."""
import csv, sys
R = sys.argv[1] if len(sys.argv) > 1 else "../results"
f = lambda x, k=3: f"{float(x):.{k}f}"
sg = lambda x: f"${'+' if float(x) > 0 else '-'}{abs(float(x)):.2f}$"
pct = lambda x, k=1: f"{100*float(x):.{k}f}\\%"
summ = {r["quantity"]: r for r in csv.DictReader(open(f"{R}/testbed_summary.csv"))}
def sh(q):
    r = summ[q]; return f"{100*float(r['share']):.1f}\\% [{100*float(r['wilson_lo']):.1f}, {100*float(r['wilson_hi']):.1f}]"
rows = [("Robust core $\\Core(C_R)$ empty", sh("robust core empty")),
 ("Robust dual allocation $x^R$ outside $\\Core(C_R)$ (Theorem~\\ref{thm:robust})", sh("x^R outside robust core")),
 ("Shapley value outside $\\Core(C_R)$", sh("Shapley outside robust core")),
 ("Nominal dual allocation outside $\\Core(C_R)$", sh("nominal dual outside robust core")),
 ("\\quad radius 0.02 / 0.05 / 0.10", " / ".join(f"{100*float(summ[f'nominal dual outside robust core r={r}']['share']):.1f}\\%" for r in ("0.02","0.05","0.1"))),
 ("Maintenance game: core empty", sh("maintenance core empty")),
 ("Maintenance rule (i), owners pay own maintenance, outside core", sh("rule (i) outside maintenance core")),
 ("Maintenance rule (ii), equal sharing, outside core", sh("rule (ii) outside maintenance core")),
 ("Maintenance rule (iii), proportional sharing, outside core", sh("rule (iii) outside maintenance core")),
 ("Least-core allocation of the maintenance game outside core", sh("least-core allocation outside maintenance core")),
 ("Shapley value of the maintenance game outside core", sh("Shapley outside maintenance core")),
 ("Units maintained, grand coalition / owners alone (mean of 5)", f"{float(summ['units maintained coop mean']['value']):.2f} / {float(summ['units maintained alone mean']['value']):.2f}")]
with open(f"{R}/tab_testbed.tex", "w") as o:
    for a, b in rows: o.write(f"{a} & {b}\\\\\n")
base = list(csv.DictReader(open(f"{R}/rts_base.csv")))
with open(f"{R}/tab_rts.tex", "w") as o:
    for r in base:
        o.write(f"{float(r['load_factor']):.2f} & {r['radius'].rstrip('0').rstrip('.') if r['radius']!='0.0' else '0'} & {f(r['beta_star'])} & {f(r['C_nominal_N'])} & {f(r['CR_N'])} & {pct(r['PoR'])} & {f(r['sum_alone'],1)} & {r['plan_coop']} & {r['plan_alone']}\\\\\n")
with open(f"{R}/tab_rts_maint.tex", "w") as o:
    for r in base:
        o.write(f"{float(r['load_factor']):.2f} & {r['radius'].rstrip('0').rstrip('.') if r['radius']!='0.0' else '0'} & {pct(r['se_rel'])} & {sg(r['eps_R'])} & {sg(r['eps_M'])} & {sg(r['exc_rule1'])} & {sg(r['exc_rule2'])} & {sg(r['exc_rule3'])}\\\\\n")
st = list(csv.DictReader(open(f"{R}/rts_stress.csv")))
with open(f"{R}/tab_stress.tex", "w") as o:
    for r in st:
        o.write(f"{r['pi']} & {float(r['load_factor']):.2f} & ${float(r['beta0']):.2f}\\pm{float(r['radius']):.2f}$ & {f(r['beta_star'],2)} & {pct(r['PoR'])} & {sg(r['exc_xR'])} & {sg(r['exc_nominal'])} & {sg(r['exc_shapley'])} & {sg(r['exc_rule1'])} & {sg(r['exc_rule2'])} & {sg(r['exc_rule3'])}\\\\\n")
n = lambda k: sum(float(r[k]) > 1e-7 for r in st)
print("stress: xR out", n("exc_xR"), "nominal out", n("exc_nominal"), "shapley out", n("exc_shapley"), "rules out", n("exc_rule1"), n("exc_rule2"), n("exc_rule3"),
      "maxPoR", max(float(r['PoR']) for r in st), "max xR", max(float(r['exc_xR']) for r in st), "epsM max", max(float(r['eps_M']) for r in st))
print("base: rules out", [(r['load_factor'], r['radius']) for r in base if max(float(r['exc_rule1']),float(r['exc_rule2']),float(r['exc_rule3']))>1e-7])

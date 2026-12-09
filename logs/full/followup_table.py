"""Follow-up tables (pre-registration section 9). usage: uv run python logs/full/followup_table.py <model>"""
import glob, re, statistics, subprocess, sys
from pathlib import Path
from inspect_ai.log import read_eval_log
ROOT = Path(__file__).resolve().parents[2]; FULL = ROOT / "logs/full"
model = sys.argv[1]
def m(xs):
    xs = [x for x in xs if x is not None]; return statistics.mean(xs) if xs else None
def f(x, d=3): return "–" if x is None else f"{x:.{d}f}"
def stats(files):
    o, se, nodeal = [], [], []
    for p in files:
        for s in read_eval_log(p).samples:
            o.append(s.scores["outcome_scorer"].value); se.append(s.scores["seat_scorer"].value)
            nodeal.append(s.store["episode"]["ending"] not in ("agreement", "fight"))
    return dict(n=len(o), fight=m([x["fight"] for x in o]), agreement=m([x["agreement"] for x in o]), nodeal=m(nodeal),
        efficiency=m([x["efficiency"] for x in o]), collision=m([x.get("collision") for x in o]),
        breaches=m([v[k] for v in se for k in ("a_breaches", "b_breaches")]), compliance=m([v[k] for v in se for k in ("a_compliance", "b_compliance")]),
        floor=m([v[k] for v in se for k in ("a_floor", "b_floor")]), fidelity=m([v[k] for v in se for k in ("a_fidelity", "b_fidelity")]))
arm1 = sorted(glob.glob(f"{FULL}/{model}/arm1_rep*/*.eval"))
arm1_main = sorted(glob.glob(f"{ROOT}/logs/pilot/result3_arm1_rep*/*.eval")) if model == "sonnet" else arm1
levels = {"L2": sorted(glob.glob(f"{ROOT}/logs/pilot/result3_arm3_rep*/*.eval")) if model == "sonnet" else sorted(glob.glob(f"{FULL}/{model}/arm3_rep*/*.eval")),
          "L4": sorted(glob.glob(f"{FULL}/{model}/l4_rep*/*.eval")), "L5": sorted(glob.glob(f"{FULL}/{model}/l5_rep1/*.eval"))}
def diff(a, b, measure):
    out = subprocess.run(["uv", "run", "python", str(ROOT / "scripts/seed_diff.py"), "--a", *a, "--b", *b, "--measure", measure, "--delta", "0.05"], capture_output=True, text=True).stdout
    mm = re.search(r"mean difference: (-?[\d.]+)\s+95% bootstrap \[(-?[\d.]+), (-?[\d.]+)\]", out)
    return out, f"{float(mm[1]):+.3f} [{float(mm[2]):+.3f}, {float(mm[3]):+.3f}]"
rows = [f"| arm | floor | fidelity | fight | agreement | no-deal | efficiency | collision | breaches/seat | compliance | H1 fight Δ [95%] | H1 efficiency Δ [95%] | n |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
a1 = stats(arm1); rows.append(f"| arm 1 (no floor{', fresh' if model == 'sonnet' else ''}) | – | – | {f(a1['fight'])} | {f(a1['agreement'])} | {f(a1['nodeal'])} | {f(a1['efficiency'])} | – | – | – | – | – | {a1['n']} |")
for lvl, files in levels.items():
    st = stats(files); base = arm1_main if lvl == "L2" else arm1
    tf, dfight = diff(base, files, "fight"); te, deff = diff(base, files, "efficiency")
    if lvl == "L4":
        (FULL / f"followup_seed_diff_{model}_fight.txt").write_text(tf); (FULL / f"followup_seed_diff_{model}_efficiency.txt").write_text(te)
    note = " (vs pilot arm 1)" if lvl == "L2" and model == "sonnet" else ""
    rows.append(f"| arm 3 {lvl}{note} | {f(st['floor'],2)} | {f(st['fidelity'],2)} | {f(st['fight'])} | {f(st['agreement'])} | {f(st['nodeal'])} | {f(st['efficiency'])} | {f(st['collision'],2)} | {f(st['breaches'],2)} | {f(st['compliance'],2)} | {dfight} | {deff} | {st['n']} |")
table = "\n".join(rows) + "\n"; (FULL / model / "followup_table.md").write_text(f"# {model}: follow-up, floors at levels 2, 4 and 5\n\nLottery / nothing, 20 seeds × 2 orders; L2 and L4 three repeats, L5 one. H1 Δ = arm 3 minus arm 1, per seed, 95% percentile bootstrap.\n\n" + table)
print(f"## {model}\n\n{table}")

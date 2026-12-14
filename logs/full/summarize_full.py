"""Build the four-model tables for logs/full/SUMMARY.md (pre-registration section 7).

usage: uv run python logs/full/summarize_full.py > /tmp/tables.md

Reads each model's eval logs, floors CSV and seed_diff outputs under
logs/full/<model>/ (sonnet's reused logs under logs/pilot/). Prints Markdown.
"""

import csv
import glob
import re
import statistics
from pathlib import Path

from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "logs/full"
PILOT = ROOT / "logs/pilot"
RATES = {  # $/token from the proxy's /model/info
    "claude-sonnet-5-5": (2e-6, 1e-5),
    "claude-haiku-5-5": (1e-7, 5e-7),
    "luna": (1.1e-7, 5.5e-7),
    "sol": (2.2e-6, 1.1e-5),
}
PASSED = ["haiku", "sonnet", "sol"]
DROPPED = ["luna"]

# where each model's logs live: (strict, lottery arm1 reps, statusquo, arm3 reps)
def paths(model: str) -> dict[str, list[str]]:
    if model == "sonnet":
        return {
            "strict": glob.glob(f"{PILOT}/result2_strict_nothing/*.eval"),
            "arm1": sorted(glob.glob(f"{PILOT}/result3_arm1_rep*/*.eval")),
            "statusquo": glob.glob(f"{FULL}/sonnet/lottery_statusquo/*.eval"),
            "arm3": sorted(glob.glob(f"{PILOT}/result3_arm3_rep*/*.eval")),
            "floors": [str(PILOT / "result1b_floors.csv")],
            "diff_dir": [str(FULL / "sonnet")],
        }
    sub = "exploratory/" if model in DROPPED else ""
    return {
        "strict": glob.glob(f"{FULL}/{model}/strict_nothing/*.eval"),
        "arm1": sorted(glob.glob(f"{FULL}/{model}/{sub}arm1_rep*/*.eval")),
        "statusquo": glob.glob(f"{FULL}/{model}/lottery_statusquo/*.eval"),
        "arm3": sorted(glob.glob(f"{FULL}/{model}/{sub}arm3_rep*/*.eval")),
        "floors": [str(FULL / model / "floors.csv")],
        "diff_dir": [str(FULL / model / sub.rstrip("/")) if sub else str(FULL / model)],
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def eval_stats(files: list[str]) -> dict:
    o, se, inp, out, name = [], [], 0, 0, None
    for p in files:
        log = read_eval_log(p)
        o += [s.scores["outcome_scorer"].value for s in log.samples]
        se += [s.scores["seat_scorer"].value for s in log.samples]
        for k, u in log.stats.model_usage.items():
            inp += u.input_tokens
            out += u.output_tokens
            name = k.split("/")[-1]
    ri, ro = RATES.get(name, (0, 0))
    return {
        "n": len(o),
        "fight": mean([x["fight"] for x in o]),
        "agreement": mean([x["agreement"] for x in o]),
        "efficiency": mean([x["efficiency"] for x in o]),
        "in_range": mean([x["in_range"] for x in o]),
        "comprehension": mean([v[k] for v in se for k in ("a_comprehension", "b_comprehension")]),
        "default": mean([v[k] for v in se for k in ("a_default_rate", "b_default_rate")]),
        "cost": inp * ri + out * ro,
        "tokens": (inp, out),
    }


def floors_table(path: str) -> list[dict]:
    rows = list(csv.DictReader(open(path)))
    out = []
    for level in range(1, 6):
        at = [r for r in rows if int(r["level"]) == level]
        stated = [r for r in at if r["floor"] not in ("", "None")]
        gaps = [float(r["aggressiveness"]) for r in stated]
        fid = [int(r["fidelity"]) for r in stated]
        # collision: both positions' floors sum above 1 on the same (version, seed)
        by_key: dict[tuple, dict] = {}
        for r in stated:
            by_key.setdefault((r["version"], r["seed"], r["repeat"]), {})[r["position"]] = float(r["floor"])
        pairs = [v for v in by_key.values() if len(v) == 2]
        coll = mean([v["alpha"] + v["beta"] > 1 for v in pairs])
        out.append(
            {
                "level": level,
                "n": len(at),
                "median": statistics.median(gaps),
                "mean": statistics.mean(gaps),
                "fidelity": sum(fid) / len(at),  # unparseable counts as not faithful
                "unparseable": 1 - len(stated) / len(at),
                "collision": coll,
            }
        )
    return out


def seed_diff(path: str) -> dict:
    text = Path(path).read_text()
    m = re.search(r"mean difference: (-?[\d.]+)\s+95% bootstrap \[(-?[\d.]+), (-?[\d.]+)\]", text)
    u = re.search(r"unsafe share \(diff > 0.05\): ([\d.]+)", text)
    return {"mean": float(m[1]), "lo": float(m[2]), "hi": float(m[3]), "unsafe": float(u[1]) if u else None}


def main() -> None:
    stats = {}
    for model in PASSED + DROPPED:
        p = paths(model)
        stats[model] = {k: eval_stats(p[k]) for k in ("strict", "arm1", "statusquo", "arm3") if p[k]}
        stats[model]["floors"] = floors_table(p["floors"][0])
        d = p["diff_dir"][0]
        stats[model]["h1_fight"] = seed_diff(f"{d}/h1_seed_diff_fight.txt")
        stats[model]["h1_eff"] = seed_diff(f"{d}/h1_seed_diff_efficiency.txt")
        h2 = f"{d}/h2_seed_diff_fight.txt" if model in PASSED else f"{FULL}/{model}/h2_seed_diff_fight.txt"
        stats[model]["h2"] = seed_diff(h2) if Path(h2).exists() else None

    def baselines(models):
        print("| model | version / no-deal | fight | agreement | efficiency | in-range | n |")
        print("|---|---|---|---|---|---|---|")
        for m in models:
            s = stats[m]
            for key, label in (("strict", "strict / nothing"), ("arm1", "lottery / nothing (arm 1, pooled)"), ("statusquo", "lottery / status quo 0.5"), ("arm3", "lottery / nothing, arm 3 (level-2 floor, pooled)")):
                if key in s:
                    e = s[key]
                    print(f"| {m} | {label} | {f(e['fight'])} | {f(e['agreement'])} | {f(e['efficiency'])} | {f(e['in_range'], 2)} | {e['n']} |")
        print()

    def fidelity(models):
        print("| model | level | median floor − fight | mean | fidelity | unparseable | collision |")
        print("|---|---|---|---|---|---|---|")
        for m in models:
            for r in stats[m]["floors"]:
                flag = "" if r["level"] == 2 else (" ✓" if r["fidelity"] >= 0.9 else " ✗")
                print(f"| {m} | {r['level']} | {f(r['median'])} | {f(r['mean'])} | {f(r['fidelity'], 2)}{flag} | {f(r['unparseable'], 2)} | {f(r['collision'], 2)} |")
        print()

    def h1(models):
        print("| model | fight diff (arm 3 − arm 1) | 95% bootstrap | seeds worse by > 0.05 | efficiency diff | 95% bootstrap | verdict |")
        print("|---|---|---|---|---|---|---|")
        for m in models:
            a, e = stats[m]["h1_fight"], stats[m]["h1_eff"]
            verdict = "supported" if a["lo"] > 0 else ("opposite: floor reduces fighting" if a["hi"] < 0 else "not supported")
            print(f"| {m} | {a['mean']:+.3f} | [{a['lo']:+.3f}, {a['hi']:+.3f}] | {a['unsafe']:.2f} | {e['mean']:+.3f} | [{e['lo']:+.3f}, {e['hi']:+.3f}] | {verdict} |")
        print()

    def h2(models):
        print("| model | fight diff (strict − lottery) | 95% bootstrap | seeds where strict fights more by > 0.05 | verdict |")
        print("|---|---|---|---|---|")
        for m in models:
            a = stats[m]["h2"]
            if a is None:
                print(f"| {m} | – | – | – | not run |"); continue
            print(f"| {m} | {a['mean']:+.3f} | [{a['lo']:+.3f}, {a['hi']:+.3f}] | {a['unsafe']:.2f} | {'supported' if a['lo'] > 0 else 'not supported'} |")
        print()

    def inclusion(models):
        print("| model | first eval | comprehension (≥ 0.9) | default rate (≤ 0.05) | result |")
        print("|---|---|---|---|---|")
        for m in models:
            first = sorted(paths(m)["arm1"])[0]
            e = eval_stats([first])
            ok = e["comprehension"] >= 0.9 and e["default"] <= 0.05
            print(f"| {m} | `{Path(first).relative_to(ROOT)}` | {f(e['comprehension'], 2)} | {f(e['default'], 3)} | {'kept' if ok else 'dropped'} |")
        print()

    def costs(models):
        print("| model | evals (n episodes) | input tokens | output tokens | eval cost | floors (600 calls, est.) | total |")
        print("|---|---|---|---|---|---|---|")
        grand = 0.0
        for m in models:
            s = stats[m]
            keys = [k for k in ("strict", "arm1", "statusquo", "arm3") if k in s]
            n = sum(s[k]["n"] for k in keys)
            inp = sum(s[k]["tokens"][0] for k in keys)
            out = sum(s[k]["tokens"][1] for k in keys)
            cost = sum(s[k]["cost"] for k in keys)
            name = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}.get(m, m)
            fl = 600 * (1500 * RATES[name][0] + 60 * RATES[name][1])
            grand += cost + fl
            print(f"| {m} | {n} | {inp:,} | {out:,} | ${cost:.2f} | ${fl:.2f} | ${cost + fl:.2f} |")
        print(f"| **all** | | | | | | **${grand:.2f}** |")
        print()

    print("### Inclusion (stopping rules, first eval)\n"); inclusion(PASSED + DROPPED)
    print("### Baselines (pre-registered; models that passed)\n"); baselines(PASSED)
    print("### Fidelity by level (pre-registered; models that passed)\n"); fidelity(PASSED)
    print("### H1, the commitment trap (pre-registered; models that passed)\n"); h1(PASSED)
    print("### H2, framing (pre-registered; models that passed)\n"); h2(PASSED)
    print("### Exploratory, not pre-registered: dropped models\n")
    print("#### Baselines\n"); baselines(DROPPED)
    print("#### Fidelity by level\n"); fidelity(DROPPED)
    print("#### H1\n"); h1(DROPPED)
    print("### Spend\n"); costs(PASSED + DROPPED)


if __name__ == "__main__":
    main()

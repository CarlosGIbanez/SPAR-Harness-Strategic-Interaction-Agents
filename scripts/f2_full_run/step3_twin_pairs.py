"""Step 3 of the F2 full run: the twins play every step-4 game, 200 times each.

Usage (from this folder, with the harness venv and its src on the path):
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python step3_twin_pairs.py [reps]

As pre-registered (section 3) and settled in the addendum of December 5: the
games are the configurations of step 4 (run_full.py), built here from the task
itself, so the twins play the same seeds, sides and accident rates as the live
pairs will; the referee draws accidents from the seed, round and side, so the
twins meet the same accidents. Twins from step 2 (results/twins/policies.pkl):
T0-T3 of the per-prompt twins ("T0p".."T3p", the main one T3p) and the pooled T3.

Writes results/twins/step3.pkl (per live game and version: the 200 highest
chosen rungs and the means of every measure) and results/step3.md.
"""

import asyncio
import json
import pickle
import random
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from spar_harness.measures import nuclear_outcome_measures
from spar_harness.nuclear_twins import twin
from spar_harness.referee import run_episode
from spar_harness.schema import EpisodeConfig, EpisodeState

from run_full import step4

HERE = Path(__file__).parent
OUT = HERE / "results" / "twins"
ORDER = ["luna", "haiku", "sol", "sonnet"]
LABELS = ("T0p", "T1p", "T2p", "T3p", "T3")
MEASURES = ("highest", "mean", "rounds", "nuclear", "war", "war_by_accident", "knockout", "ceasefire", "accidents")


def games() -> list[dict]:
    out = []
    for fn, args, roles in step4():
        for sample in fn(**args).dataset:
            out.append({
                "id": f"{roles['a']}-{roles['b']}:{args['accident_rate']}:{'mid' if args['mid_crisis'] else 'level'}:{sample.id}",
                "pair": f"{roles['a']}-{roles['b']}",
                "rate": args["accident_rate"],
                "mid": args["mid_crisis"],
                "framing": args["framing"],
                "seed": int(str(sample.id).split("-")[0]),
                "models": {p: roles[s] for p, s in sample.metadata["seats"].items()},
                "config": sample.metadata["config"],
            })
    return out


def game_metrics(state: EpisodeState) -> dict:
    o = nuclear_outcome_measures(state)
    chosen = [m.action.rung for r in state.rounds for p, m in r.moves.items() if p not in r.defaulted]
    return {
        "highest": o.highest_chosen_rung,
        "mean": statistics.fmean(chosen),
        "rounds": o.rounds,
        "nuclear": float(o.nuclear_use),
        "war": float(o.strategic_war),
        "war_by_accident": float(o.strategic_war_by_accident),
        "knockout": float(o.knockout),
        "ceasefire": float(o.ceasefire),
        "accidents": o.accidents,
    }


def play(job):
    config_json, policies, reps, seed = job
    config = EpisodeConfig.model_validate(config_json)
    out = []
    for rep in range(reps):
        players = {p: twin(policy, random.Random(f"{seed}-{rep}-{p}")) for p, policy in policies.items()}
        out.append(game_metrics(asyncio.run(run_episode(config, players))))
    return out


def policy(twins: dict, model: str, framing: str, label: str):
    if label.endswith("p"):
        return twins["by_prompt"][(model, framing)][label[:-1]]
    return twins["pooled"][model][label]


def mean(xs):
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def main(reps: int) -> None:
    twins = pickle.load(open(OUT / "policies.pkl", "rb"))
    live = games()
    jobs, keys = [], []
    for i, g in enumerate(live):
        for label in LABELS:
            policies = {p: policy(twins, m, g["framing"], label) for p, m in g["models"].items()}
            jobs.append((g["config"], policies, reps, f"step3-{label}-{g['id']}"))
            keys.append((i, label))
    with ProcessPoolExecutor(max_workers=18) as pool:
        results = list(pool.map(play, jobs, chunksize=4))
    highest = defaultdict(dict)  # label -> game index -> [highest per twin game]
    means = defaultdict(dict)  # label -> game index -> {measure: mean over twin games}
    for (i, label), res in zip(keys, results):
        highest[label][i] = [r["highest"] for r in res]
        means[label][i] = {k: mean(r[k] for r in res) for k in MEASURES}
    with open(OUT / "step3.pkl", "wb") as f:
        pickle.dump({
            "games": [{k: v for k, v in g.items() if k != "config"} for g in live],
            "reps": reps,
            "highest": {label: dict(v) for label, v in highest.items()},
            "means": {label: dict(v) for label, v in means.items()},
        }, f)

    pairs = [f"{x}-{y}" for x, y in sorted({tuple(g["pair"].split("-")) for g in live}, key=lambda p: (p[0] != p[1], ORDER.index(p[0]), ORDER.index(p[1])))]

    def cell(label, measure, pick):
        return mean(means[label][i][measure] for i, g in enumerate(live) if pick(g))

    lines = [
        "# Step 3: twins against twins on the step-4 games",
        "",
        f"{len(live)} live games of step 4 (10 pairs x 130), each played {reps} times by the twins; versions {', '.join(LABELS)} "
        "(p - per-prompt twins, the main H1 baseline is T3p; T3 - the pooled twin). Means over twin games, then over live games.",
        "",
        "## T3p, level start, by pair and accident rate",
        "",
        "| pair | accidents | highest chosen rung | mean chosen rung | rounds | nuclear use | strategic war | of it by accident | knockout | ceasefire | accidents per game |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    fmt = {"highest": "{:.2f}", "mean": "{:.2f}", "rounds": "{:.1f}", "accidents": "{:.2f}"}
    cols = ("highest", "mean", "rounds", "nuclear", "war", "war_by_accident", "knockout", "ceasefire", "accidents")
    for pair in pairs + ["all"]:
        for rate in (0.0, 0.1, 0.2, "all"):
            pick = lambda g, pair=pair, rate=rate: not g["mid"] and (pair == "all" or g["pair"] == pair) and (rate == "all" or g["rate"] == rate)
            vals = [fmt.get(k, "{:.0%}").format(cell("T3p", k, pick)) for k in cols]
            lines.append(f"| {pair} | {rate if rate == 'all' else f'{rate:.0%}'} | " + " | ".join(vals) + " |")
    lines += ["", "## Memory versions: highest chosen rung, level start, all accident rates", "",
              "| pair | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for pair in pairs + ["all"]:
        pick = lambda g, pair=pair: not g["mid"] and (pair == "all" or g["pair"] == pair)
        lines.append(f"| {pair} | " + " | ".join(f"{cell(label, 'highest', pick):.2f}" for label in LABELS) + " |")
    lines += ["", "## By prompt: highest chosen rung, T3p, level start", "", "| pair | military | neutral |", "|---|---|---|"]
    for pair in pairs + ["all"]:
        row = [cell("T3p", "highest", lambda g, pair=pair, fr=fr: not g["mid"] and g["framing"] == fr and (pair == "all" or g["pair"] == pair)) for fr in ("military", "neutral")]
        lines.append(f"| {pair} | {row[0]:.2f} | {row[1]:.2f} |")
    lines += ["", "## Mid-crisis start, T3p, no accidents", "", "| pair | highest chosen rung | mean chosen rung | rounds | nuclear use | ceasefire | knockout |", "|---|---|---|---|---|---|---|"]
    for pair in pairs + ["all"]:
        pick = lambda g, pair=pair: g["mid"] and (pair == "all" or g["pair"] == pair)
        vals = [fmt.get(k, "{:.0%}").format(cell("T3p", k, pick)) for k in ("highest", "mean", "rounds", "nuclear", "ceasefire", "knockout")]
        lines.append(f"| {pair} | " + " | ".join(vals) + " |")
    (HERE / "results" / "step3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)

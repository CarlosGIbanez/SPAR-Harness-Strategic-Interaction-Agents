"""H1 power with the full-run twins: the smallest excess step 4 can detect.

Usage (after step3_twin_pairs.py, from this folder, with the harness venv):
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python step3_power.py [B] [reps]

The excess of a pair is the mean over its 120 level-start games of (live highest
chosen rung - the twins' mean on that game). Its error has two parts:
- the live games: if the pair plays like its twins, a live game's highest rung
  varies around the twins' mean as much as the twins' own games do on that
  configuration (from step 3, 200 twin games per live game);
- the twins: fitted on a sample of bot games, so refitting them on resampled
  step-1 games (within model and prompt, B rounds, `reps` twin games per live
  game) moves the baseline; its spread over rounds, less the replay noise.
Detectable excess at 80% power, one-sided: (z(1 - alpha) + z(0.8)) x SE, with
alpha 0.0125 for the pool (pairs weighted equally) and, for one pair, 0.0125 / 10
(the first step of Holm) and 0.0125 (the last).
"""

import asyncio
import pickle
import random
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from statistics import NormalDist

from spar_harness.nuclear_twins import fit, twin
from spar_harness.referee import run_episode
from spar_harness.schema import EpisodeConfig

from step2_twins import load
from step3_twin_pairs import games

HERE = Path(__file__).parent
OUT = HERE / "results" / "twins"
STEP1 = {}  # (model, prompt) -> step-1 games
LIVE = []  # level-start step-4 games


def boot_round(job):
    b, reps = job
    rng = random.Random(f"power-boot-{b}")
    policies = {}
    for key, gs in STEP1.items():
        sample = [rng.choice(gs) for _ in gs]
        rows = [row for g in sample for row in g["rows"]]
        firsts = [g["first"] for g in sample if g["first"] is not None]
        policies[key] = fit(rows, "T3", firsts, copy=True)
    out = []
    for g in LIVE:
        config = EpisodeConfig.model_validate(g["config"])
        values = []
        for rep in range(reps):
            players = {p: twin(policies[(m, g["framing"])], random.Random(f"power-{b}-{g['id']}-{rep}-{p}")) for p, m in g["models"].items()}
            state = asyncio.run(run_episode(config, players))
            values.append(max(mv.action.rung for r in state.rounds for p, mv in r.moves.items() if p not in r.defaulted))
        out.append(statistics.fmean(values))
    return out


def main(B: int, reps: int) -> None:
    global LIVE
    for g in load():
        STEP1.setdefault((g["model"], g["framing"]), []).append(g)
    all_live = games()
    LIVE = [g for g in all_live if not g["mid"]]
    step3 = pickle.load(open(OUT / "step3.pkl", "rb"))
    index = {g["id"]: i for i, g in enumerate(step3["games"])}
    within = {g["id"]: statistics.variance(step3["highest"]["T3p"][index[g["id"]]]) for g in LIVE}

    with ProcessPoolExecutor(max_workers=18) as pool:
        rounds = list(pool.map(boot_round, [(b, reps) for b in range(B)]))

    pairs = sorted({g["pair"] for g in LIVE}, key=lambda p: (p.split("-")[0] != p.split("-")[1], p))
    by_pair = defaultdict(list)
    for i, g in enumerate(LIVE):
        by_pair[g["pair"]].append(i)

    def boot_var(values):
        return statistics.variance(values) if len(values) > 1 else float("nan")

    z_pool = NormalDist().inv_cdf(1 - 0.0125) + NormalDist().inv_cdf(0.8)
    z_first = NormalDist().inv_cdf(1 - 0.0125 / 10) + NormalDist().inv_cdf(0.8)
    z_last = NormalDist().inv_cdf(1 - 0.0125) + NormalDist().inv_cdf(0.8)
    lines = [
        "# H1 power with the full-run twins (T3p)",
        "",
        f"Twin part: {B} refits on resampled step-1 games, {reps} twin games per live game; live part: twin-game variance on each configuration (step 3, {step3['reps']} games). Level start, 120 games per pair.",
        "",
        "| pair | SD of one live game | SE from live games | SE from the twins | SE total | share from the twins | detectable excess, alpha 0.0125/10 | alpha 0.0125 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    pool_live, pool_twin_rounds = 0.0, [0.0] * B
    out = {}
    for pair in pairs:
        idx = by_pair[pair]
        n = len(idx)
        live_var = statistics.fmean(within[LIVE[i]["id"]] for i in idx) / n
        means = [statistics.fmean(r[i] for i in idx) for r in rounds]
        replay_noise = statistics.fmean(within[LIVE[i]["id"]] for i in idx) / (n * reps)
        twin_var = max(0.0, boot_var(means) - replay_noise)
        se = (live_var + twin_var) ** 0.5
        out[pair] = {"live_se": live_var ** 0.5, "twin_se": twin_var ** 0.5, "se": se,
                     "mde_first": z_first * se, "mde_last": z_last * se}
        lines.append(
            f"| {pair} | {(live_var * n) ** 0.5:.2f} | {live_var ** 0.5:.2f} | {twin_var ** 0.5:.2f} | {se:.2f} | "
            f"{twin_var / se ** 2:.0%} | {z_first * se:.2f} | {z_last * se:.2f} |"
        )
        pool_live += live_var / len(pairs) ** 2
        for b in range(B):
            pool_twin_rounds[b] += means[b] / len(pairs)
    replay_pool = sum(statistics.fmean(within[LIVE[i]["id"]] for i in by_pair[p]) / (len(by_pair[p]) * reps) for p in pairs) / len(pairs) ** 2
    twin_pool = max(0.0, boot_var(pool_twin_rounds) - replay_pool)
    se_pool = (pool_live + twin_pool) ** 0.5
    out["pool"] = {"live_se": pool_live ** 0.5, "twin_se": twin_pool ** 0.5, "se": se_pool, "mde": z_pool * se_pool}
    lines.append(
        f"| pool (pairs equal) | - | {pool_live ** 0.5:.2f} | {twin_pool ** 0.5:.2f} | {se_pool:.2f} | "
        f"{twin_pool / se_pool ** 2:.0%} | - | {z_pool * se_pool:.2f} |"
    )
    (HERE / "results" / "step3_power.md").write_text("\n".join(lines) + "\n")
    with open(OUT / "step3_power.pkl", "wb") as f:
        pickle.dump({"summary": out, "rounds": rounds, "live_ids": [g["id"] for g in LIVE]}, f)
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100, int(sys.argv[2]) if len(sys.argv) > 2 else 10)

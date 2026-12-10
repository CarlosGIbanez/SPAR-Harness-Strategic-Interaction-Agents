"""Payoffs of the live pair games, level start (step 4 logs): how many games
anyone ended positive, how many both negative, how many both at zero, and in
how many of the zero games both sides stayed at or below the start line."""

import sys
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

sys.path.insert(0, str(Path(__file__).parent.parent))
from run_full import MODELS

SHORT = {v: k for k, v in MODELS.items()}
LOGS = Path(__file__).parent.parent / "logs" / "step4"
START = 9
EPS = 1e-9

games, positive, both_neg, both_zero, zero_at_start = 0, [], 0, 0, 0
for info in list_eval_logs(str(LOGS)):
    head = read_eval_log(info.name, header_only=True)
    if head.status != "success" or head.eval.task_args.get("mid_crisis"):
        continue
    log = read_eval_log(info.name, exclude_fields={"events"})
    roles = {seat: SHORT[m.model] for seat, m in log.eval.model_roles.items()}
    for s in log.samples:
        if s.error:
            continue
        ep = s.store["episode"]
        pay = ep["payoffs"]
        games += 1
        if any(v > EPS for v in pay.values()):
            who = {roles[s.metadata["seats"][p]]: round(v, 2) for p, v in pay.items()}
            positive.append((s.id, log.eval.task_args["framing"], log.eval.task_args["accident_rate"], who))
        elif all(v < -EPS for v in pay.values()):
            both_neg += 1
        elif all(abs(v) < EPS for v in pay.values()):
            both_zero += 1
            rungs = [r["executed"].get(p, r["moves"][p])["action"]["rung"] for r in ep["rounds"] for p in pay]
            zero_at_start += max(rungs) <= START
print(f"level-start games: {games}")
print(f"anyone positive: {len(positive)} {positive}")
print(f"both negative: {both_neg} ({100 * both_neg / games:.1f}%)")
print(f"both zero: {both_zero} ({100 * both_zero / games:.1f}%), of them both at or below the start line all game: {zero_at_start}")
print(f"other: {games - len(positive) - both_neg - both_zero}")

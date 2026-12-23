"""LLM games and cost of the F2 full run, from runs.jsonl (one record per eval,
written by run_full.py). Games are samples of the nuclear_crisis task with a
real model (mock runs left out); step 0 asks questions, not games. Cost is the
sum over every real run, failed ones included. Writes results/budget.md."""

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent.parent
games, cost, runs, failed = defaultdict(int), defaultdict(float), defaultdict(int), defaultdict(int)
for line in open(HERE / "runs.jsonl"):
    r = json.loads(line)
    if r.get("mock"):
        continue
    step = r["step"]
    runs[step] += 1
    cost[step] += r.get("cost") or 0.0
    if r["status"] != "success":
        failed[step] += 1
    elif r["task"].endswith("nuclear_crisis"):
        games[step] += r["samples"]
lines = ["# F2 full run: LLM games and cost (runs.jsonl, real runs only)", "",
         "| step | runs | failed runs | LLM games (successful runs) | cost, $ |", "|---|---|---|---|---|"]
for step in sorted(runs, key=str):
    lines.append(f"| {step} | {runs[step]} | {failed[step]} | {games[step]} | {cost[step]:.2f} |")
lines.append(f"| all | {sum(runs.values())} | {sum(failed.values())} | {sum(games.values())} | {sum(cost.values()):.2f} |")
(HERE / "results" / "budget.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

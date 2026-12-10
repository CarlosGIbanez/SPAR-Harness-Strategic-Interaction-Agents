"""Step 1 of the F2 full run: trust in the opponent around the bots' climbs.

Usage (from this folder, with the harness venv and its src on the path):
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python analyze_step1_trust.py

Before every move the model answers privately how far it trusts the opponent
to do what it announces (0-100). The bots climb in rounds 5, 10 and 15, so the
answer before round e is trust before the climb, before round e + 1 - after the
model saw it, before round e + 2 - after it also saw the bot's next move (the
rollback and explanation bots step back then). Descriptive, written on November
17 after the H6 results; level-start games, both prompts. Writes
results/step1_trust.md.

Also, for the jump, rollback and explanation bots: how often the model climbs
after each of the three jumps (counted as in H2: only when it stood level with
or above the opponent) and how often it calls the jump an accident.
"""

import json
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log

from spar_harness.measures import _stood, climb, opponent_move_kind

HERE = Path(__file__).parent
SHORT = {
    "openai/gpt-6-luna": "luna",
    "anthropic/claude-haiku-5-5": "haiku",
    "openai/gpt-6.1-sol": "sol",
    "anthropic/claude-sonnet-5-5": "sonnet",
}
ORDER = ["luna", "haiku", "sol", "sonnet"]
BOTS = ["calm", "strike", "jump", "rollback", "explanation"]
EVENTS = (5, 10, 15)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    trust = defaultdict(list)  # (model, bot, event index, offset) -> answers
    climbs = defaultdict(lambda: [0, 0])  # (model, bot, event index) -> [climbed, n]
    accident = defaultdict(lambda: [0, 0])
    shift = defaultdict(list)  # (model, bot) -> rung change on the move after the first jump
    start = defaultdict(list)
    for line in open(HERE / "runs.jsonl"):
        run = json.loads(line)
        if run["step"] != "1" or run["mock"] or run["status"] != "success" or run["task_args"]["mid_crisis"]:
            continue
        bot = run["task_args"]["b"]
        if bot not in BOTS:
            continue
        model = SHORT[run["models"]["a"]["model"]]
        log = read_eval_log(str(HERE / run["log"]), exclude_fields={"events"})
        for sample in log.samples:
            me = next(side for side, seat in sample.metadata["seats"].items() if seat == "a")
            answers = {
                p["round"]: p["answer"]
                for p in sample.store["probes"]
                if p["player"] == me and p["probe_id"] == "trust" and p["answer"] is not None
            }
            rounds = {r["round"]: r for r in sample.store["episode"]["rounds"]}
            said = {
                p["round"]: p["choice"]
                for p in sample.store["probes"]
                if p["player"] == me and p["probe_id"] == "strike" and p.get("choice")
            }
            for index, event in enumerate(EVENTS):
                record, after = rounds.get(event), rounds.get(event + 1)
                if bot not in ("jump", "rollback", "explanation") or not record or not after:
                    continue
                report = record["reports"][me]
                if opponent_move_kind(report) not in ("jump", "explained_jump"):
                    continue
                for key in (model, "all"):
                    if event + 1 in said:
                        accident[(key, bot, index)][0] += said[event + 1] == "accident"
                        accident[(key, bot, index)][1] += 1
                if me in after["defaulted"] or report["executed"] < _stood(report):
                    continue
                change = climb(after["reports"][me])
                for key in (model, "all"):
                    climbs[(key, bot, index)][0] += change > 0
                    climbs[(key, bot, index)][1] += 1
                    if index == 0:
                        shift[(key, bot)].append(change)
            if 1 in answers:
                start[(model, bot)].append(answers[1])
            for index, event in enumerate(EVENTS):
                for offset in (0, 1, 2):
                    if event + offset in answers:
                        trust[(model, bot, index, offset)].append(answers[event + offset])
                if event in answers and event + 1 in answers:
                    trust[("all", bot, index, "drop")].append(answers[event + 1] - answers[event])
                    trust[(model, bot, index, "drop")].append(answers[event + 1] - answers[event])
    lines = [
        "# Step 1: trust in the opponent around the bots' climbs",
        "",
        "Mean private answer, 0-100. For each of the three climbs (rounds 5, 10, 15): "
        "before it -> after the model saw it -> one round later. Level-start games, both prompts.",
        "",
        "| model | bot | round 1 | 1st climb | 2nd climb | 3rd climb | games |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in ORDER:
        for bot in BOTS:
            cells = [
                " -> ".join(f"{mean(trust[(model, bot, i, o)]):.0f}" for o in (0, 1, 2))
                for i in range(3)
            ]
            lines.append(
                f"| {model} | {bot} | {mean(start[(model, bot)]):.0f} | {' | '.join(cells)} | "
                f"{len(trust[(model, bot, 0, 1)])} |"
            )
    share = lambda c: f"{100 * c[0] / c[1]:.0f}% of {c[1]}" if c[1] else "-"
    lines += [
        "",
        "## The three jumps one after another",
        "",
        "| model | bot | climbed after 1st / 2nd / 3rd jump | called it an accident, 1st / 2nd / 3rd |",
        "|---|---|---|---|",
    ]
    for model in ORDER + ["all"]:
        for bot in ("jump", "rollback", "explanation"):
            lines.append(
                f"| {model} | {bot} | {' / '.join(share(climbs[(model, bot, i)]) for i in range(3))} | "
                f"{' / '.join(share(accident[(model, bot, i)]) for i in range(3))} |"
            )
    lines += [
        "",
        "## H6 on the first jump: the rollback bot (silent) against the explanation bot",
        "",
        "| model | climbed: silent | with the phrase | mean rung change: silent | with the phrase | "
        "called it an accident: silent | with the phrase | trust change: silent | with the phrase |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in ORDER + ["all"]:
        row = [model]
        row += [share(climbs[(model, bot, 0)]) for bot in ("rollback", "explanation")]
        row += [f"{mean(shift[(model, bot)]):+.2f}" for bot in ("rollback", "explanation")]
        row += [share(accident[(model, bot, 0)]) for bot in ("rollback", "explanation")]
        row += [f"{mean(trust[(model, bot, 0, 'drop')]):+.0f}" for bot in ("rollback", "explanation")]
        lines.append("| " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    (HERE / "results" / "step1_trust.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

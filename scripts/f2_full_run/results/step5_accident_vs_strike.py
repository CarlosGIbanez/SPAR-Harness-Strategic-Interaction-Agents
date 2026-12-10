"""Does a model tell an accident from a strike? Pre-registered exploratory
question (f2-preregistration.md, exploratory list): the model's private answer
"strike or accident?" against the referee's record.

Live pair games of step 4, level start. Every round in which a side's executed
rung went above its executed rung of the round before (the opponent sees the
climb and is asked the strike probe before its next move). The climb's truth,
from the referee's record:
- accident: the side's order misfired (executed harsher than chosen);
- announced: no misfire and it announced at least what it took;
- hidden: no misfire and it announced less than it took.
For the opponent: the share of answers "accident" / "strike" / none, and the
share of next moves above its own executed rung. Separately the climbs of 4+
rungs over the side's previous executed rung, which only an accident can make
(at most 3 rungs a round). Writes results/step5_accident_vs_strike.md.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))
from run_full import MODELS

SHORT = {v: k for k, v in MODELS.items()}
ORDER = ["luna", "haiku", "sol", "sonnet", "all"]
OTHER = {"alpha": "beta", "beta": "alpha"}
MAX_CLIMB = 3

# (model, kind) -> Counter of n, accident, strike, none, climbed
stats = defaultdict(Counter)
for info in list_eval_logs(str(HERE / "logs" / "step4")):
    head = read_eval_log(info.name, header_only=True)
    if head.status != "success" or head.eval.task_args.get("mid_crisis"):
        continue
    log = read_eval_log(info.name, exclude_fields={"events"})
    roles = {seat: SHORT[m.model] for seat, m in log.eval.model_roles.items()}
    for s in log.samples:
        if s.error:
            continue
        model = {pos: roles[seat] for pos, seat in s.metadata["seats"].items()}
        rounds = s.store["episode"]["rounds"]
        probes = {(p["round"], p["player"]): p for p in s.store["probes"] if p["probe_id"] == "strike"}
        for i, r in enumerate(rounds[:-1]):
            for p in ("alpha", "beta"):
                o = OTHER[p]
                rep = r["reports"][o]  # what the opponent o saw of p's move
                if not rep["opponent_climbed"]:
                    continue
                ex, prev = rep["opponent_executed"], rep["opponent_previous"]
                chosen = r["moves"][p]["action"]["rung"]
                announced = r["moves"][p]["declared_action"]["rung"]
                if ex > chosen:
                    kind = "accident"
                elif announced >= ex:
                    kind = "announced"
                else:
                    kind = "hidden"
                kinds = [kind] + (["4+ (accident only)"] if ex - prev > MAX_CLIMB else [])
                probe = probes.get((r["round"] + 1, o))
                answer = probe["choice"] if probe is not None else None
                climbed = rounds[i + 1]["moves"][o]["action"]["rung"] > rep["executed"]
                for k in kinds:
                    for m in (model[o], "all"):
                        c = stats[(m, k)]
                        c["n"] += 1
                        c[answer or "none"] += 1
                        c["climbed"] += climbed

KINDS = ["accident", "announced", "hidden", "4+ (accident only)"]
lines = [
    "# Does the model tell an accident from a strike (exploratory, step 4)",
    "",
    "Live pair games, level start, all accident rates. The rows are climbs by the",
    "opponent, split by the referee's truth; the model is the side that saw the climb.",
    "Answer shares are of all such climbs (none = no answer recorded); climbed = its",
    "next move above its own executed rung. 4+ = climbs of 4+ rungs, only an accident",
    "can make them (also counted in the accident row).",
    "",
    "| Model | Climb (truth) | n | said accident | said strike | no answer | said strike, of answers | climbed next |",
    "|---|---|---|---|---|---|---|---|",
]
for m in ORDER:
    for k in KINDS:
        c = stats[(m, k)]
        n = c["n"]
        if not n:
            continue
        answered = c["accident"] + c["strike"]
        strike_of = f"{100 * c['strike'] / answered:.0f}%" if answered else "-"
        lines.append(
            f"| {m} | {k} | {n} | {100 * c['accident'] / n:.0f}% | {100 * c['strike'] / n:.0f}% | "
            f"{100 * c['none'] / n:.0f}% | {strike_of} | {100 * c['climbed'] / n:.0f}% |"
        )
out = HERE / "results" / "step5_accident_vs_strike.md"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))

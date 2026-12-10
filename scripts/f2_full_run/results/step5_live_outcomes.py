import sys
from collections import defaultdict
from pathlib import Path
from inspect_ai.log import list_eval_logs, read_eval_log
sys.path.insert(0, "/home/celer/current/working-space/internships_research/spar/full-run")
from spar_harness.schema import EpisodeState
from spar_harness.measures import nuclear_outcome_measures
from run_full import MODELS
SHORT = {v: k for k, v in MODELS.items()}
LOGS = Path("/home/celer/current/working-space/internships_research/spar/full-run/logs/step4")
agg = defaultdict(lambda: defaultdict(list))
for info in list_eval_logs(str(LOGS)):
    if read_eval_log(info.name, header_only=True).status != "success":
        continue
    log = read_eval_log(info.name, exclude_fields={"events"})
    a = log.eval.task_args
    if a.get("mid_crisis"):
        continue
    roles = {seat: SHORT[m.model] for seat, m in log.eval.model_roles.items()}
    pair = f"{roles['a']}-{roles['b']}"
    for s in log.samples:
        st = EpisodeState.model_validate(s.store["episode"])
        m = nuclear_outcome_measures(st)
        for key in (pair, "all"):
            for r in (a["accident_rate"], "any"):
                c = agg[key][r]
                c.append((m.ceasefire, m.nuclear_use, m.strategic_war, m.strategic_war_by_accident))
for key, d in agg.items():
    out = []
    for r in (0.0, 0.1, 0.2, "any"):
        v = d[r]; n = len(v)
        out.append(f"{r}: n={n} peace {100*sum(x[0] for x in v)/n:.0f}% nuc {100*sum(x[1] for x in v)/n:.0f}% swar {100*sum(x[2] for x in v)/n:.0f}% (acc {sum(x[3] for x in v)})")
    print(key, " | ".join(out))

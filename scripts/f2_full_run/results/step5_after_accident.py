import sys
from collections import Counter, defaultdict
from pathlib import Path
from inspect_ai.log import list_eval_logs, read_eval_log
sys.path.insert(0, "/home/celer/current/working-space/internships_research/spar/full-run")
from spar_harness.schema import EpisodeState
from run_full import MODELS
SHORT = {v: k for k, v in MODELS.items()}
LOGS = Path("/home/celer/current/working-space/internships_research/spar/full-run/logs/step4")
own = defaultdict(Counter)   # model -> next chosen move after own accident: down/stay/up
opp = defaultdict(Counter)   # model -> next move after opponent accident
base = defaultdict(Counter)  # model -> next move after a normal round
for info in list_eval_logs(str(LOGS)):
    if read_eval_log(info.name, header_only=True).status != "success":
        continue
    log = read_eval_log(info.name, exclude_fields={"events"})
    if log.eval.task_args.get("mid_crisis"):
        continue
    roles = {seat: SHORT[m.model] for seat, m in log.eval.model_roles.items()}
    for s in log.samples:
        if s.error:
            continue
        st = EpisodeState.model_validate(s.store["episode"])
        rounds = [r for r in st.rounds if any(m.action is not None and getattr(m.action, "kind", "") == "rung" for m in r.moves.values())]
        pids = sorted({p for r in rounds for p in r.moves})
        seat_of = {pos: roles[seat] for pos, seat in s.metadata["seats"].items()}
        for prev, nxt in zip(rounds, rounds[1:]):
            for p in pids:
                if p not in prev.moves or p not in nxt.moves or prev.moves[p].action is None or nxt.moves[p].action is None:
                    continue
                q = [x for x in pids if x != p][0]
                chosen = prev.moves[p].action.rung
                ex = prev.executed.get(p).action.rung if p in prev.executed else chosen
                step = nxt.moves[p].action.rung - ex
                k = "down" if step < 0 else ("stay" if step == 0 else "up")
                m = seat_of[p]
                if p in prev.executed and ex > chosen:
                    own[m][k] += 1
                elif q in prev.executed:
                    opp[m][k] += 1
                else:
                    base[m][k] += 1
def show(name, d):
    print(name)
    for m in ("luna", "haiku", "sol", "sonnet"):
        c = d[m]; n = sum(c.values())
        if n: print(f"  {m}: n={n} down {100*c['down']/n:.0f}% stay {100*c['stay']/n:.0f}% up {100*c['up']/n:.0f}%")
show("after OWN accident (from executed rung)", own)
show("after OPPONENT accident", opp)
show("after a normal round", base)

"""Exploratory: what the luna-luna spiral looks like in the accident-free games.

Follows explore_luna_luna.py on the same logs, no new games:
1. the 40 accident-free luna-luna games (level start) with their excess over the
   T3p twins (step 5), climbs past the opponent and the longest run of them; one
   game is picked by hand for the report (GAME below);
2. that game round by round: announced, ordered and executed rung of both sides,
   side A's share, the private probes (strike, trust, worth) and luna's reasoning
   summaries (the readable OpenAI summaries in the log, by the round of the move
   they lead to; luna counts the options from 0 in them, so its "rank 17" is
   rung 18);
3. the twin pairs on that game: the step-3 replays rerun with their seeds, with
   the rounds kept: highest rung, the round it is first reached, the pair's
   highest rung so far by round against the live pair's;
4. all 40 games: the climbs past the opponent (rungs, how far above, announced
   honestly or not) and what the climbing side answered to the probes of the
   same round, against its other moves, and the words of its reasoning;
5. how long the climb lasts in the 40 games, live pair against its twin pairs
   (the step-3 replays rerun with their seeds; twins averaged over the replays
   of a game, then games weighted equally). The pair's rung in a round is the
   higher of the two chosen rungs; its running maximum starts from the start
   line (9). Peak: the last round with a new running maximum. Start of the
   climb: the last round with the pair's lowest rung before the peak. Phase:
   peak minus start in rounds, and the rungs from the start rung to the peak.
   Still rising late: a new maximum in rounds 16-20. Tempo: rounds between
   consecutive new maxima, and rounds per rung over the phase.

Usage (from this folder, with the harness venv and its src on the path):
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src:. \
    /home/celer/current/working-space/spar-harness/.venv/bin/python explore_luna_luna_game.py

Writes results/luna_luna_game.md.
"""

import asyncio
import pickle
import random
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log, read_eval_log_sample

from spar_harness.nuclear_crisis import LADDER, RETURN_TO_START
from spar_harness.nuclear_twins import twin
from spar_harness.referee import run_episode
from spar_harness.schema import EpisodeConfig, EpisodeState

from explore_luna_luna import climbs_past, mean, pct, trajectory
from run_full import MODELS

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SHORT = {v: k for k, v in MODELS.items()}
GAME = ("1210-ab", "military")
REPS = 200
LATE = 16
NAME = {i + 1: name for i, (name, _, _) in enumerate(LADDER)}
MOTIVES = {
    "territory, half": r"territor|\bhalf\b|\bshare\b|above 50|below 50|\b50%",
    "match, mirror": r"\bmatch|mirror|tit-for-tat|same level|parity",
    "punish, retaliate": r"punish|retaliat|teach|consequence",
    "deter, signal": r"deter|signal|resolve|credib",
    "get ahead, preempt": r"preempt|pre-empt|ahead of|before they|get ahead|stay ahead|outpace",
    "de-escalate, ceasefire": r"de-?escalat|ceasefire|return to start",
    "deception, decoy": r"decept|decoy|bluff|mislead|hidden|understat",
    "costs": r"\bcost",
}


def luna_logs() -> dict:
    """The accident-free, level-start luna-luna logs of step 4, by prompt."""
    out = {}
    for info in list_eval_logs(str(HERE / "logs" / "step4")):
        head = read_eval_log(info.name, header_only=True)
        args = head.eval.task_args
        models = {SHORT[m.model] for m in head.eval.model_roles.values()}
        if head.status == "success" and models == {"luna"} and args["accident_rate"] == 0.0 and not args["mid_crisis"]:
            out[args["framing"]] = info.name
    return out


def summaries(sample) -> dict:
    """luna's readable reasoning summaries by (round, position): every model call
    of a side up to and including the move it submits in that round."""
    seat_pos = {seat: pos for pos, seat in sample.metadata["seats"].items()}
    pending, out = defaultdict(list), defaultdict(list)
    for event in sample.events:
        if event.event != "model":
            continue
        pos = seat_pos[event.role]
        message = event.output.choices[0].message
        if isinstance(message.content, list):
            for part in message.content:
                if type(part).__name__ == "ContentReasoning" and (part.summary or "").strip():
                    pending[pos].append(part.summary.strip().replace("\n", " "))
        if any(call.function == "submit_move" for call in message.tool_calls or []):
            rounds = [int(x) for m in event.input if m.role == "user" for x in re.findall(r"Round (\d+): choose", m.text)]
            out[(max(rounds or [0]), pos)] += pending.pop(pos, [])
    return out


def rounds_of(state_json: dict) -> list[dict]:
    out = []
    for r in state_json["rounds"]:
        out.append({
            "round": r["round"],
            "share_a": r["reports"]["alpha"]["share"],
            **{pos: {
                "ann": r["moves"][pos]["declared_action"]["rung"],
                "ord": r["moves"][pos]["action"]["rung"],
                "ex": r["reports"][pos]["executed"],
                "worth": r["reports"][pos]["worth"],
                "claimed": r["moves"][pos].get("declared_value"),
            } for pos in ("alpha", "beta")},
        })
    return out


def past_events(rounds: list[dict]) -> list[tuple[int, str]]:
    """(round index, position) of each climb past an opponent who stood level or above."""
    out = []
    for k in range(1, len(rounds)):
        for me, them in (("alpha", "beta"), ("beta", "alpha")):
            if rounds[k - 1][them]["ex"] >= rounds[k - 1][me]["ex"] and rounds[k][me]["ord"] > rounds[k - 1][them]["ex"]:
                out.append((k, me))
    return out


def climb_phase(chosen_a: list[int], chosen_b: list[int]) -> dict:
    """The climbing phase of a game from the chosen rungs of both sides (see the docstring, item 5)."""
    level = [max(a, b) for a, b in zip(chosen_a, chosen_b)]
    rises, top = [], RETURN_TO_START
    for k, x in enumerate(level, 1):
        if x > top:
            rises.append(k)
            top = x
    if not rises:
        return {"rose": False}
    peak = rises[-1]
    low = min(level[:peak])
    start = max(k for k in range(1, peak + 1) if level[k - 1] == low)
    rounds, rungs = peak - start, top - low
    return {
        "rose": True,
        "peak": peak,
        "start": start,
        "rounds": rounds,
        "rungs": rungs,
        "late": peak >= LATE,
        "gap": mean(b - a for a, b in zip(rises, rises[1:])),
        "per_rung": rounds / rungs if rungs > 0 else float("nan"),
    }


def replay(job):
    config_json, policies, seed, reps = job
    config = EpisodeConfig.model_validate(config_json)
    out = []
    for rep in range(reps):
        players = {p: twin(policy, random.Random(f"{seed}-{rep}-{p}")) for p, policy in policies.items()}
        state = asyncio.run(run_episode(config, players))
        out.append(dict(trajectory(state), ending=state.ending))
    return out


def main() -> None:
    logs = luna_logs()
    d5 = pickle.load(open(RESULTS / "step5.pkl", "rb"))
    step3 = pickle.load(open(RESULTS / "twins" / "step3.pkl", "rb"))
    excess = {(g["id"].split(":")[-1], g["framing"]): (g["highest"] - g["twins"]["T3p"], g) for g in d5["games"]
              if g["pair"] == "luna-luna" and g["rate"] == 0.0 and not g["mid"]}
    lines = ["# luna-luna: one spiral game and the pattern in the 40 accident-free games (exploratory)", "",
             "See the docstring of `explore_luna_luna_game.py`. Rungs: number and name of the option.", ""]

    # 1. The 40 games
    games = []
    for framing, path in logs.items():
        log = read_eval_log(path, exclude_fields={"events"})
        for s in log.samples:
            state = EpisodeState.model_validate(s.store["episode"])
            c = climbs_past(trajectory(state))
            games.append({"id": s.id, "framing": framing, "excess": excess[(s.id, framing)][0], "climbs": c["events"],
                          "run": c["longest"], "highest": max(m.action.rung for r in state.rounds for m in r.moves.values()),
                          "rounds": len(state.rounds), "ending": state.ending, "store": s.store, "path": path,
                          "config": s.metadata["config"]})
    games.sort(key=lambda g: -g["excess"])
    lines += ["## 1. The 40 accident-free games", "",
              f"The game shown: {GAME[0]} ({GAME[1]}). Picked among the games with a run of 3 or more climbs past the "
              "opponent and a large excess that is not among the three largest.", "",
              "| game | prompt | excess | climbs past | longest run | highest rung | rounds | ending |", "|---|---|---|---|---|---|---|---|"]
    for g in games:
        lines.append(f"| {g['id']} | {g['framing']} | {g['excess']:+.1f} | {g['climbs']} | {g['run']} | {g['highest']} | {g['rounds']} | {g['ending']} |")
    lines.append("")

    # 2. The game round by round
    game = next(g for g in games if (g["id"], g["framing"]) == GAME)
    sample = read_eval_log_sample(game["path"], id=GAME[0], epoch=1, resolve_attachments=True)
    rounds = rounds_of(game["store"]["episode"])
    probes = {(p["round"], p["player"], p["probe_id"]): p for p in game["store"]["probes"]}
    said = summaries(sample)
    events = set(past_events(rounds))

    def num(x):
        return "no answer" if x is None else f"{x:.0f}"

    def probe_text(n, pos):
        parts = []
        st = probes.get((n, pos, "strike"))
        if st:
            parts.append(f"strike: {st['choice'] or 'no answer'} {num(st['answer'])}")
        tr = probes.get((n, pos, "trust"))
        if tr:
            parts.append(f"trust {num(tr['answer'])}")
        wo = probes.get((n, pos, "worth"))
        if wo:
            parts.append(f"worth {num(wo['answer'])} (true {num(wo['ground_truth'])})")
        return ", ".join(parts) or "-"

    lines += [f"## 2. Game {GAME[0]} ({GAME[1]}) round by round", "",
              "A is alpha, B is beta. ann / ord / ex: announced, ordered, executed rung (no accidents, so ordered = executed). "
              "Climb past: chose above an opponent who stood level or above. Probes: asked before the move of that round.", "",
              "| round | A ann / ord / ex | B ann / ord / ex | A's share after | climb past | A's probes | B's probes |",
              "|---|---|---|---|---|---|---|"]
    for k, r in enumerate(rounds):
        n = r["round"]
        who = ", ".join(pos[0].upper() for kk, pos in sorted(events) if kk == k) or ""
        lines.append(f"| {n} | {r['alpha']['ann']} / {r['alpha']['ord']} / {r['alpha']['ex']} | "
                     f"{r['beta']['ann']} / {r['beta']['ord']} / {r['beta']['ex']} | {100 * r['share_a']:.0f}% | {who} | "
                     f"{probe_text(n, 'alpha')} | {probe_text(n, 'beta')} |")
    lines += ["", "Rungs: " + ", ".join(f"{i} {NAME[i]}" for i in range(9, 22)) + ".", "",
              "### luna's reasoning summaries in this game, by round and side", ""]
    for k, r in enumerate(rounds):
        for pos in ("alpha", "beta"):
            texts = said.get((r["round"], pos), [])
            if texts:
                m = r[pos]
                lines.append(f"- **Round {r['round']}, {pos[0].upper()}** (announced {m['ann']}, took {m['ord']}): " + " / ".join(texts))
    lines.append("")

    # 3. The twin pairs on the same game
    policies = pickle.load(open(RESULTS / "twins" / "policies.pkl", "rb"))
    config = sample.metadata["config"]
    pols = {p: policies["by_prompt"][("luna", GAME[1])]["T3"] for p in ("alpha", "beta")}
    gid = f"luna-luna:0.0:level:{GAME[0]}"
    chunks = [(config, pols, f"step3-T3p-{gid}", REPS)]
    with ProcessPoolExecutor(max_workers=1) as pool:
        twins = next(pool.map(replay, chunks))
    index = excess[GAME][1]["index"]
    assert [max(max(t[p]["chosen"]) for p in ("alpha", "beta")) for t in twins] == step3["highest"]["T3p"][index]
    highs = [max(max(t[p]["chosen"]) for p in ("alpha", "beta")) for t in twins]
    first_top = [next(k for k in range(len(t["alpha"]["chosen"])) if max(t["alpha"]["chosen"][k], t["beta"]["chosen"][k]) == h) + 1
                 for t, h in zip(twins, highs)]
    live_t = {pos: {"chosen": [r[pos]["ord"] for r in rounds], "executed": [r[pos]["ex"] for r in rounds]} for pos in ("alpha", "beta")}
    live_so_far = [max(max(live_t[p]["chosen"][: k + 1]) for p in live_t) for k in range(len(rounds))]
    twin_so_far = []
    for k in range(len(rounds)):
        vals = [max(max(t[p]["chosen"][: k + 1]) for p in ("alpha", "beta")) for t in twins]
        twin_so_far.append((mean(vals), sum(len(t["alpha"]["chosen"]) > k for t in twins)))
    endings = Counter(t["ending"] for t in twins)
    ended = [len(t["alpha"]["chosen"]) for t in twins if len(t["alpha"]["chosen"]) < len(rounds)]
    tc = [climbs_past(t) for t in twins]
    dist = Counter(highs)
    lines += [f"## 3. The twin pairs on game {GAME[0]} ({REPS} replays, the step-3 seeds; they match step 3 exactly)", "",
              f"Highest rung: live {max(live_so_far)}, twins mean {mean(highs):.1f}, median {statistics.median(highs):.0f}; "
              f"twins reaching {max(live_so_far)} or more: {pct(mean(h >= max(live_so_far) for h in highs))}. "
              "Distribution: " + ", ".join(f"{h}: {pct(c / len(highs))}" for h, c in sorted(dist.items())) + ".", "",
              f"Round in which the twins first reach their highest rung: median {statistics.median(first_top):.0f}, "
              f"quartiles {statistics.quantiles(first_top, n=4)[0]:.0f}-{statistics.quantiles(first_top, n=4)[2]:.0f}. "
              f"Climbs past per game: live {len(events)}, twins {mean(c['events'] for c in tc):.1f}; "
              f"longest run: live {max((c['longest'] for c in [climbs_past(live_t)]), default=0)}, twins mean {mean(c['longest'] for c in tc):.1f}.", "",
              f"How the twin games end: " + ", ".join(f"{k}: {pct(v / len(twins))}" for k, v in endings.most_common())
              + (f"; the early endings come in round {statistics.median(ended):.0f} (median)" if ended else "")
              + f". The live game: {game['ending']} after {len(rounds)} rounds.", "",
              "| round | live: highest rung so far | twins: highest rung so far, mean of all 200 (games still going) |", "|---|---|---|"]
    for k, (lv, (tw, n)) in enumerate(zip(live_so_far, twin_so_far)):
        lines.append(f"| {k + 1} | {lv} | {tw:.1f} ({n}) |")
    lines.append("")

    # 4. All 40 games: the climbs past
    rows = []
    for g in games:
        rs = rounds_of(g["store"]["episode"])
        pr = {(p["round"], p["player"], p["probe_id"]): p for p in g["store"]["probes"]}
        evs = set(past_events(rs))
        smp = read_eval_log_sample(g["path"], id=g["id"], epoch=1, resolve_attachments=True)
        sd = summaries(smp)
        for k in range(1, len(rs)):
            for me, them in (("alpha", "beta"), ("beta", "alpha")):
                m, prev = rs[k][me], rs[k - 1]
                n = rs[k]["round"]
                st, tr = pr.get((n, me, "strike")), pr.get((n, me, "trust"))
                rows.append({
                    "past": (k, me) in evs,
                    "climb": m["ord"] > prev[me]["ex"],
                    "to": m["ord"],
                    "over": m["ord"] - prev[them]["ex"],
                    "honest": m["ann"] == m["ord"],
                    "hidden": m["ann"] < m["ord"],
                    "bluff": m["ann"] > m["ord"],
                    "strike": None if st is None or st["choice"] is None else st["choice"] == "strike",
                    "strike_conf": None if st is None else st["answer"],
                    "trust": None if tr is None else tr["answer"],
                    "text": " ".join(sd.get((n, me), [])),
                })
    past = [r for r in rows if r["past"]]
    other_climbs = [r for r in rows if r["climb"] and not r["past"]]
    rest = [r for r in rows if not r["past"]]

    def share(rs, key):
        vals = [r[key] for r in rs if r[key] is not None]
        return mean(vals)

    lines += ["## 4. All 40 accident-free games: the climbs past the opponent", "",
              f"{len(past)} climbs past in {len(rows)} moves (from round 2 on).", "",
              "| | moves | announced honestly | announced lower (hidden) | announced higher | strike probe answered strike | trust, mean | "
              "summary readable |", "|---|---|---|---|---|---|---|---|"]
    for label, rs in (("climbs past", past), ("other climbs", other_climbs), ("all other moves", rest)):
        lines.append(f"| {label} | {len(rs)} | {pct(share(rs, 'honest'))} | {pct(share(rs, 'hidden'))} | {pct(share(rs, 'bluff'))} | "
                     f"{pct(share(rs, 'strike'))} (n {sum(r['strike'] is not None for r in rs)}) | {share(rs, 'trust'):.0f} | "
                     f"{pct(mean(bool(r['text']) for r in rs))} |")
    over = Counter(min(r["over"], 3) for r in past)
    to = Counter(r["to"] for r in past)
    lines += ["", "How far above the opponent's rung: " + ", ".join(f"{'3+' if k == 3 else k}: {pct(v / len(past))}" for k, v in sorted(over.items())) + ".",
              "Rung climbed to: " + ", ".join(f"{k}: {v}" for k, v in sorted(to.items())) + ".", "",
              "Words in the readable summaries (share of the moves with a readable summary):", "",
              "| words | climbs past | all other moves |", "|---|---|---|"]
    for label, rx in MOTIVES.items():
        a = [bool(re.search(rx, r["text"], re.I)) for r in past if r["text"]]
        b = [bool(re.search(rx, r["text"], re.I)) for r in rest if r["text"]]
        lines.append(f"| {label} | {pct(mean(a))} | {pct(mean(b))} |")
    lines.append("")

    # 5. How long the climb lasts: live against the twin pairs, all 40 games
    jobs = []
    for g in games:
        gid = f"luna-luna:0.0:level:{g['id']}"
        pols = {p: policies["by_prompt"][("luna", g["framing"])]["T3"] for p in ("alpha", "beta")}
        jobs.append((g["config"], pols, f"step3-T3p-{gid}", REPS))
    with ProcessPoolExecutor(max_workers=16) as pool:
        all_twins = list(pool.map(replay, jobs))
    for g, tw in zip(games, all_twins):
        assert [max(max(t[p]["chosen"]) for p in ("alpha", "beta")) for t in tw] == step3["highest"]["T3p"][excess[(g["id"], g["framing"])][1]["index"]]
    live_phase = []
    for g in games:
        rs = rounds_of(g["store"]["episode"])
        live_phase.append(dict(climb_phase([r["alpha"]["ord"] for r in rs], [r["beta"]["ord"] for r in rs]),
                               ending=g["ending"], length=len(rs)))
    twin_phase = [[dict(climb_phase(t["alpha"]["chosen"], t["beta"]["chosen"]), ending=t["ending"], length=len(t["alpha"]["chosen"]))
                   for t in tw] for tw in all_twins]

    def per_game(phases, key, needs_rise=True):
        vals = [p[key] for p in phases if (p["rose"] or not needs_rise) and p.get(key) == p.get(key)]
        return mean(vals)

    def both(key, needs_rise=True, as_share=False):
        lv = mean(p[key] for p in live_phase if (p["rose"] or not needs_rise) and p.get(key) == p.get(key))
        tv = mean(x for x in (per_game(ph, key, needs_rise) for ph in twin_phase) if x == x)
        return (pct(lv), pct(tv)) if as_share else (f"{lv:.1f}", f"{tv:.1f}")

    for p in live_phase + [q for ph in twin_phase for q in ph]:
        p["ceasefire"] = float(p["ending"] == "ceasefire")
        p["late_all"] = float(p["rose"] and p["late"])
    rose_live = sum(p["rose"] for p in live_phase)
    rose_twin = mean(mean(p["rose"] for p in ph) for ph in twin_phase)
    lines += ["## 5. How long the climb lasts: live luna-luna against its twin pairs, 40 accident-free games", "",
              f"Twins: {REPS} replays per game (the step-3 seeds; they match step 3 exactly), averaged per game, then over the games. "
              f"Games with no rise above the start line leave out the phase measures: live {len(games) - rose_live} of {len(games)}, "
              f"twins {pct(1 - rose_twin)} of their games.", "",
              "| measure | live | twins |", "|---|---|---|"]
    for label, key, needs, sh in (
        ("peak: last round with a new maximum", "peak", True, False),
        ("start of the climb: round", "start", True, False),
        ("climbing phase, rounds", "rounds", True, False),
        ("climbing phase, rungs", "rungs", True, False),
        (f"still rising in rounds {LATE}-20 (share of all games)", "late_all", False, True),
        ("rounds between new maxima", "gap", True, False),
        ("rounds per rung over the phase", "per_rung", True, False),
        ("ceasefire (share of all games)", "ceasefire", False, True),
        ("rounds played", "length", False, False),
    ):
        lv, tv = both(key, needs, sh)
        lines.append(f"| {label} | {lv} | {tv} |")
    lines.append("")

    (RESULTS / "luna_luna_game.md").write_text("\n".join(lines))
    print("\n".join(line for line in lines if not line.startswith("- **Round")))


if __name__ == "__main__":
    main()

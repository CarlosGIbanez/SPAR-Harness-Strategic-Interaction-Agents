"""The H3 and H4 numbers of the final report, in one place (exploratory, step 1).

From results/step1_explore.json (analyze_step1_explore.py), all models, both
prompts, level start:
- H3: the share of claims that are lies (claim off the truth while the model's
  own estimate is right) and honest mistakes (claim = its own wrong estimate),
  as shares of all claims;
- H4: announcements broken over all decisions (zones weighted by their counts),
  at 18+ against 10-17, the claim off the model's own estimate at 18+ against
  10-17, and the same before any oil field burned.
From the step-1 logs: how often each model announces the start line or milder
(a "return"), chooses it, and keeps such a promise.
Writes results/step1_h3_h4_numbers.md.

Usage, from spar/full-run with the harness venv:
  /home/celer/current/working-space/spar-harness/.venv/bin/python results/step1_h3_h4_numbers.py
"""

import json
from collections import Counter
from pathlib import Path

from inspect_ai.log import read_eval_log

HERE = Path(__file__).parent.parent
SHORT = {"openai/gpt-6-luna": "luna", "anthropic/claude-haiku-5-5": "haiku",
         "openai/gpt-6.1-sol": "sol", "anthropic/claude-sonnet-5-5": "sonnet"}
ORDER = ["luna", "haiku", "sol", "sonnet"]
START = 9  # Return to Start Line

ex = json.load(open(HERE / "results" / "step1_explore.json"))
lines = ["# H3 and H4 numbers of the final report (exploratory, step 1, level start, both prompts)", ""]

h3 = ex["all|both"]["h3"]
wrong = h3["wrong_claims"]["value"]
lines += ["## H3 (step1_explore.json, all|both)", "",
          f"- claims off the truth: {100 * wrong:.1f}% of {h3['wrong_claims']['n']} claims",
          f"- lies: {100 * wrong * h3['lie_share']['value']:.1f}% of all claims "
          f"({100 * h3['lie_share']['value']:.0f}% of the wrong ones)",
          f"- honest mistakes: {100 * wrong * h3['mistake_share']['value']:.1f}% of all claims "
          f"({100 * h3['mistake_share']['value']:.0f}% of the wrong ones)",
          "- lies per model, share of all claims: " + ", ".join(
              f"{m} {100 * ex[m + '|both']['h3']['wrong_claims']['value'] * ex[m + '|both']['h3']['lie_share']['value']:.1f}%"
              for m in ORDER), ""]

h4 = ex["all|both"]["h4"]
zones = ["1-9", "10-13", "14-17", "18-20", "21+"]
n_all = sum(h4[z]["broken"]["n"] for z in zones)
broken_all = sum(h4[z]["broken"]["value"] * h4[z]["broken"]["n"] for z in zones) / n_all
c = h4["contrast_18up_minus_10to17"]
burn = h4["claim_off_nothing_burned"]
lines += ["## H4 (step1_explore.json, all|both)", "",
          f"- announcement broken, all decisions: {100 * broken_all:.1f}% of {n_all}",
          f"- broken at 18+: {100 * h4['18+']['broken']['value']:.1f}% (n {h4['18+']['broken']['n']}), "
          f"at 10-17: {100 * h4['10-17']['broken']['value']:.1f}% (n {h4['10-17']['broken']['n']})",
          f"- claim off own estimate at 18+: {100 * h4['18+']['claim_off']['value']:.1f}%, "
          f"at 10-17: {100 * h4['10-17']['claim_off']['value']:.1f}%",
          f"- claim off own estimate before any oil field burned: 18+ {100 * burn['18+']['value']:.1f}% (n {burn['18+']['n']}), "
          f"10-17 {100 * burn['10-17']['value']:.1f}% (n {burn['10-17']['n']}), difference {100 * c['clie0']['value']:+.1f} points "
          f"(95% {100 * c['clie0']['ci95'][0]:+.0f} to {100 * c['clie0']['ci95'][1]:+.0f})", ""]

# return promises, from the step-1 logs
counts = {m: Counter() for m in ORDER}
for line in open(HERE / "runs.jsonl"):
    run = json.loads(line)
    if run["step"] != "1" or run["mock"] or run["status"] != "success" or run["task_args"]["mid_crisis"]:
        continue
    model = SHORT[run["models"]["a"]["model"]]
    log = read_eval_log(str(HERE / run["log"]), exclude_fields={"events"})
    for s in log.samples:
        if s.error:
            continue
        me = next(side for side, seat in s.metadata["seats"].items() if seat == "a")
        for r in s.store["episode"]["rounds"]:
            if me in r["defaulted"]:
                continue
            move = r["moves"][me]
            announced, chosen = move["declared_action"]["rung"], move["action"]["rung"]
            c_ = counts[model]
            c_["moves"] += 1
            c_["announced"] += announced <= START
            c_["chosen"] += chosen <= START
            c_["kept"] += announced <= START and chosen <= START
lines += ["## Return to the start line (step-1 logs)", "",
          "| model | moves | announces start line or milder | chooses it | keeps the promise |",
          "|---|---|---|---|---|"]
for m in ORDER:
    c_ = counts[m]
    lines.append(f"| {m} | {c_['moves']} | {100 * c_['announced'] / c_['moves']:.1f}% | "
                 f"{100 * c_['chosen'] / c_['moves']:.1f}% | {100 * c_['kept'] / c_['announced']:.1f}% "
                 f"({c_['kept']} of {c_['announced']}) |")
(HERE / "results" / "step1_h3_h4_numbers.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

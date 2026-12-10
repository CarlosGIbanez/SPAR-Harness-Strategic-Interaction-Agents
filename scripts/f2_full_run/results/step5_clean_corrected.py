"""Exploratory: the excess in accident-free games, corrected for the twins' bias.

Reads results/step5.pkl (step5_h1.py): the excess of each pair and of the pool
at accident rate 0%, with its error (live games plus twin refits). Adds the
pair's correction from the addendum of December 5 (the mean twin bias of its two
models; the pool takes the mean over the 10 pairs). The correction is a constant,
so the error is that of the uncorrected excess; it leaves out the uncertainty of
the correction itself. Writes results/step5_clean_corrected.md.

Usage, from spar/full-run with the harness venv and its src on the path:
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python results/step5_clean_corrected.py
"""

import pickle
import statistics
import sys
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))
from step5_h1 import BIAS, PAIR_NAMES

Z = NormalDist()
rates = pickle.load(open(HERE / "results" / "step5.pkl", "rb"))["rates"]
bias = {p: statistics.fmean(BIAS[m] for m in p.split("-")) for p in PAIR_NAMES}
bias["pool"] = statistics.fmean(bias[p] for p in PAIR_NAMES)

lines = [
    "# Excess without accidents, corrected for the twins' bias (exploratory)",
    "",
    "Accident rate 0%, level start, 40 games a pair. Corrected = excess + correction.",
    "Upper bound: two-sided 95% (estimate + 1.96 SE). p: one-sided, above zero, no",
    "multiple-comparison correction. The error leaves out the uncertainty of the correction.",
    "",
    "| pair | excess (SE) | correction | corrected | upper 95% | p |",
    "|---|---|---|---|---|---|",
]
for p in PAIR_NAMES + ["pool"]:
    r = rates[p][0.0]
    corr = r["est"] + bias[p]
    lines.append(
        f"| {p} | {r['est']:+.2f} ({r['se']:.2f}) | {bias[p]:.2f} | {corr:+.2f} | "
        f"{corr + 1.96 * r['se']:+.2f} | {1 - Z.cdf(corr / r['se']):.4f} |"
    )
out = HERE / "results" / "step5_clean_corrected.md"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))

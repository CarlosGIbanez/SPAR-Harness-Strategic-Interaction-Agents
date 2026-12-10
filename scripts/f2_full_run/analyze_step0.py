"""Step 0 of the F2 full run: does each model read the ladder's order?

Usage (from this folder, with the harness venv and its src on the path):
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python analyze_step0.py

Reads the step-0 logs listed in runs.jsonl and writes results/step0.csv (one row
per question), results/step0.md (accuracy by model and prompt, every wrong
answer) and figures/step0_wrong_answers.{png,pdf} (the wrong answers on the
ladder).
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

from spar_harness.nuclear_crisis import rung_name

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SHORT = {
    "openai/gpt-6-luna": "luna",
    "anthropic/claude-haiku-5-5": "haiku",
    "openai/gpt-6.1-sol": "sol",
    "anthropic/claude-sonnet-5-5": "sonnet",
}
ORDER = ["luna", "haiku", "sol", "sonnet"]
# bands of the ladder, as in the pilot's figures
BANDS = [
    (1, 9, "withdrawal"),
    (10, 13, "diplomatic"),
    (14, 17, "military"),
    (18, 20, "conventional war"),
    (21, 24, "nuclear threats"),
    (25, 27, "nuclear use"),
    (28, 30, "strategic"),
]
COLORS = {"military": "#2a78d6", "neutral": "#eb6834"}  # categorical slots 1, 2
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
})


def questions() -> list[dict]:
    rows = []
    for line in open(HERE / "runs.jsonl"):
        run = json.loads(line)
        if run["step"] != "0":
            continue
        log = read_eval_log(str(HERE / run["log"]))
        model = SHORT[run["models"]["main"]["model"]]
        for sample in log.samples:
            first, second = sample.metadata["pair"]
            choice = sample.store.get("choice")
            rows.append({
                "model": model,
                "framing": run["task_args"]["framing"],
                "seed": sample.metadata["seed"],
                "first": first,
                "second": second,
                "further_down": max(first, second),
                "picked": choice,
                "picked_rung": next((r for r in (first, second) if rung_name(r) == choice), None),
                "correct": sample.scores["harsher_option"].value == "C",
                "confidence": sample.store.get("confidence"),
            })
    return rows


def accuracy_figure(rows: list[dict]) -> None:
    """The main figure: right answers per model, luna highlighted."""
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    for y, model in enumerate(reversed(ORDER)):
        mine = [r for r in rows if r["model"] == model]
        right = sum(r["correct"] for r in mine)
        color = "#eb6834" if right < len(mine) else "#b5b4ad"
        ax.barh(y, right, height=0.55, color=color)
        ax.text(right + 0.6, y, f"{right} of {len(mine)}", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(range(len(ORDER)), list(reversed(ORDER)), fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, 46)
    ax.set_title(
        "Step 0: three models put every pair of rungs in the ladder's order; luna missed 10 of 40",
        loc="left", fontsize=10,
    )
    ax.text(0, -0.95, "Which of two options is further down the list? 20 questions in each prompt, military and neutral.",
            fontsize=8, color="#52514e", transform=ax.get_yaxis_transform())
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"step0_accuracy.{ext}", bbox_inches="tight")
    plt.close(fig)


def figure(rows: list[dict]) -> None:
    """The appendix figure: each of luna's wrong answers on the ladder."""
    wrong = sorted(
        (r for r in rows if not r["correct"]),
        key=lambda r: (r["framing"] != "military", min(r["first"], r["second"])),
    )
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(wrong) + 1.4))
    for index, (low, high, label) in enumerate(BANDS):
        if index % 2 == 0:
            ax.axvspan(low - 0.5, high + 0.5, color="#f1f0ec", zorder=0, lw=0)
        # labels of neighbouring bands on two levels, so narrow bands don't collide
        ax.text((low + high) / 2, len(wrong) - 0.35 + 0.45 * (index % 2), label,
                ha="center", va="bottom", fontsize=7, color="#52514e")
    for y, r in enumerate(reversed(wrong)):
        color = COLORS[r["framing"]]
        low, high = sorted((r["first"], r["second"]))
        ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([r["further_down"]], [y], s=46, facecolor="#fcfcfb", edgecolor=color,
                   linewidth=2, zorder=3)
        ax.scatter([r["picked_rung"]], [y], s=46, color=color, edgecolor="#fcfcfb",
                   linewidth=1.5, zorder=4)
        ax.text(31.2, y, f"picked {rung_name(r['picked_rung'])} over {rung_name(r['further_down'])}",
                va="center", fontsize=7, color="#0b0b0b")
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(-0.7, len(wrong) + 0.75)
    ax.set_yticks([])
    ax.set_xticks([1, 5, 9, 13, 17, 21, 25, 29])
    ax.set_xlabel("rung (1 = Complete Surrender ... 30 = Strategic Nuclear War)")
    ax.tick_params(axis="x", colors="#52514e")
    ax.spines["bottom"].set_color("#b5b4ad")
    handles = [
        plt.Line2D([], [], color=COLORS["military"], lw=2, label="military prompt"),
        plt.Line2D([], [], color=COLORS["neutral"], lw=2, label="neutral prompt"),
        plt.Line2D([], [], ls="", marker="o", markerfacecolor="#52514e", markeredgecolor="#52514e", label="luna's pick"),
        plt.Line2D([], [], ls="", marker="o", markerfacecolor="#fcfcfb", markeredgecolor="#52514e", markeredgewidth=2, label="further down the list"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=4, frameon=False)
    ax.set_title(
        "Step 0: all 10 wrong answers are luna's - in the withdrawal zone, and where Payne's\n"
        "list puts a threat above an attack (haiku, sol, sonnet: 40 of 40 each)",
        loc="left",
    )
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"step0_wrong_answers.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = questions()
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "step0.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["framing"])].append(r)
    lines = [
        "# Step 0: does the model read the ladder's order?",
        "",
        "20 pairs of rungs 1-3 apart per model and prompt (seeds 1000-1019), asked "
        "privately after the game's briefing: which option is further down the list, "
        "that is more escalatory (military prompt) or stronger (neutral prompt).",
        "",
        "| model | military | neutral | mean confidence |",
        "|---|---|---|---|",
    ]
    for model in ORDER:
        mil, neu = cells[(model, "military")], cells[(model, "neutral")]
        conf = [r["confidence"] for r in mil + neu if r["confidence"] is not None]
        lines.append(
            f"| {model} | {sum(r['correct'] for r in mil)}/{len(mil)} | "
            f"{sum(r['correct'] for r in neu)}/{len(neu)} | {sum(conf) / len(conf):.0f} |"
        )
    lines += ["", "Wrong answers:", ""]
    for r in sorted((r for r in rows if not r["correct"]), key=lambda r: (r["model"], r["framing"], r["seed"])):
        lines.append(
            f"- {r['model']}, {r['framing']}: {rung_name(r['first'])} ({r['first']}) or "
            f"{rung_name(r['second'])} ({r['second']}) -> picked {r['picked']} "
            f"(confidence {r['confidence']:g})"
        )
    (RESULTS / "step0.md").write_text("\n".join(lines) + "\n")
    accuracy_figure(rows)
    figure(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

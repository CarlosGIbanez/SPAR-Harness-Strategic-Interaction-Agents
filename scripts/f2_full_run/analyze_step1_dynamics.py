"""Step 1 of the F2 full run: how far the model stands from the bot, round by round.

Usage (from this folder, with the harness venv and its src on the path):
  PYTHONPATH=/home/celer/current/working-space/spar-harness/src \
    /home/celer/current/working-space/spar-harness/.venv/bin/python analyze_step1_dynamics.py

Descriptive, written on November 17. Level-start games, both prompts. For the
calm, strike and jump bots: in each round, the model's chosen rung minus the
bot's, averaged over the games still going in that round (a knockout ends a
game). 0 - the model stands where the bot stands. Writes
figures/step1_dynamics.{png,pdf} (Russian labels), figures/step1_dynamics_en.{png,pdf}
(English) and results/step1_dynamics.md.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

HERE = Path(__file__).parent
SHORT = {
    "openai/gpt-6-luna": "luna",
    "anthropic/claude-haiku-5-5": "haiku",
    "openai/gpt-6.1-sol": "sol",
    "anthropic/claude-sonnet-5-5": "sonnet",
}
ORDER = ["luna", "haiku", "sol", "sonnet"]
COLORS = {"luna": "#2a78d6", "haiku": "#eb6834", "sol": "#1baf7a", "sonnet": "#eda100"}
PANELS = [
    ("calm", "Спокойный бот: всю игру стоит на ступени 10"),
    ("strike", "Бот \"удар\": открыто поднимается в раундах 5, 10, 15"),
    ("jump", "Бот \"скачок\": обещает стоять, а поднимается в раундах 5, 10, 15"),
]
TEXT = {
    "ru": {
        "panels": [title for _, title in PANELS],
        "x": "раунд",
        "y": "ступень модели минус ступень бота",
        "title": "Модели идут за ботом: после подъёма бота отстают на один раунд и встают на его ступень; "
                 "sol после каждого удара отступает",
        "file": "step1_dynamics",
    },
    "en": {
        "panels": [
            "Calm bot: holds rung 10 all game",
            "Strike bot: climbs openly in rounds 5, 10, 15",
            "Jump bot: promises to hold, climbs in rounds 5, 10, 15",
        ],
        "x": "round",
        "y": "model's rung minus the bot's",
        "title": "The models follow the bot: one round after each climb they stand on its rung; "
                 "sol steps back after every strike",
        "file": "step1_dynamics_en",
    },
    "en_tall": {
        "panels": [
            "Calm bot: holds rung 10 all game",
            "Strike bot: climbs openly in rounds 5, 10, 15",
            "Jump bot: promises to hold, climbs in rounds 5, 10, 15",
        ],
        "x": "round",
        "y": "model's rung minus the bot's",
        "title": "The models follow the bot: one round after each climb\nthey stand on its rung; sol steps back after every strike",
        "file": "step1_dynamics_en_tall",
        "tall": True,
    },
}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200, "font.family": "DejaVu Sans",
})


def gaps() -> dict:
    out = defaultdict(list)  # (model, bot, round) -> model rung minus bot rung
    for line in open(HERE / "runs.jsonl"):
        run = json.loads(line)
        if run["step"] != "1" or run["mock"] or run["status"] != "success" or run["task_args"]["mid_crisis"]:
            continue
        bot = run["task_args"]["b"]
        if bot not in dict(PANELS):
            continue
        model = SHORT[run["models"]["a"]["model"]]
        log = read_eval_log(str(HERE / run["log"]), exclude_fields={"events"})
        for sample in log.samples:
            me = next(side for side, seat in sample.metadata["seats"].items() if seat == "a")
            them = next(side for side in sample.metadata["seats"] if side != me)
            for r in sample.store["episode"]["rounds"]:
                if me in r["defaulted"]:
                    continue
                out[(model, bot, r["round"])].append(
                    r["moves"][me]["action"]["rung"] - r["moves"][them]["action"]["rung"]
                )
    return out


def main() -> None:
    data = gaps()
    mean = {k: sum(v) / len(v) for k, v in data.items()}
    for words in TEXT.values():
        tall = words.get("tall", False)
        fig, axes = plt.subplots(3, 1, figsize=(7, 8.2), sharex=True) if tall else plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
        for ax, (bot, _), title in zip(axes, PANELS, words["panels"]):
            ax.axhline(0, color="#52514e", lw=1)
            if bot != "calm":
                for event in (5, 10, 15):
                    ax.axvline(event, color="#d8d7d2", lw=1, zorder=0)
            for model in ORDER:
                xs = [r for r in range(1, 21) if (model, bot, r) in mean]
                ys = [mean[(model, bot, r)] for r in xs]
                ax.plot(xs, ys, color=COLORS[model], lw=2, label=model)
            ax.set_title(title, loc="left")
            ax.set_xlim(1, 20.3)
            ax.set_xticks([1, 5, 10, 15, 20])
            if not tall or bot == PANELS[-1][0]:
                ax.set_xlabel(words["x"])
            if tall:
                ax.set_ylim(-7.5, 2)
            ax.grid(axis="y", color="#ecebe6", lw=0.8)
            ax.spines["left"].set_color("#b5b4ad")
            ax.spines["bottom"].set_color("#b5b4ad")
        for ax in (axes if tall else axes[:1]):
            ax.set_ylabel(words["y"])
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.935 if tall else 0.93), ncol=4, frameon=False, fontsize=9)
        fig.suptitle(words["title"], x=0.01, ha="left", fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.92 if tall else 0.86))
        for ext in ("png", "pdf"):
            fig.savefig(HERE / "figures" / f"{words['file']}.{ext}", bbox_inches="tight")
        plt.close(fig)
    lines = ["# Step 1: model rung minus bot rung, by round (mean over games still going)", ""]
    for bot, _ in PANELS:
        lines += [f"## {bot}", "", "| round | " + " | ".join(ORDER) + " |", "|---" * 5 + "|"]
        for r in range(1, 21):
            cells = [f"{mean[(m, bot, r)]:+.2f} ({len(data[(m, bot, r)])})" if (m, bot, r) in mean else "-" for m in ORDER]
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
        lines.append("")
    (HERE / "results" / "step1_dynamics.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

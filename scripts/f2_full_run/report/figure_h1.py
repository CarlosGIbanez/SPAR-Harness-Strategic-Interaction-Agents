"""The H1 figures of the final report, from results/step5.pkl (step5_h1.py).

Figure 2: the highest chosen rung of a game, each live pair against its twins
on the same games, level start: (a) all games, the pre-registered test;
(b) accident-free games only. Figure 3: all pairs by accident rate.
Writes figures/step5_h1.{png,pdf} and figures/step5_rollback.{png,pdf}; with
the argument "ru", Russian labels to the same names with "_ru".
"""

import pickle
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent.parent
ORDER = ["luna-luna", "luna-haiku", "luna-sonnet", "haiku-haiku", "luna-sol",
         "haiku-sonnet", "haiku-sol", "sol-sol", "sol-sonnet", "sonnet-sonnet"]
LIVE, TWIN, MUTED, LINK = "#2a78d6", "#8d8b84", "#52514e", "#d9d7cf"
RU = sys.argv[1:] == ["ru"]
SUFFIX = "_ru" if RU else ""
T = {
    "live": ("live pair", "живая пара"),
    "twins": ("its twins", "её двойники"),
    "all": ("all pairs", "все пары"),
    "sa": ("a spiral would put the blue dot significantly right of the grey one", "спираль - если синяя точка значимо правее серой"),
    "ta": ("(a) All games, accidents 0/10/20%\n(pre-registered test)", "(а) Все игры, аварии 0/10/20%\n(проверка из пре-регистрации)"),
    "tb": ("(b) Accident-free games only\n(exploratory)", "(б) Только игры без аварий\n(исследовательское)"),
    "x": ("Highest rung of the game, mean", "Самая высокая ступень за игру, среднее"),
    "t3": ("With accidents the twins pull away upward", "С авариями двойники уходят выше живых"),
    "s3": ("after its own accident the model steps back, the twin does not",
           "после своей аварии модель откатывается, двойник - нет"),
    "rate": ("Accident rate", "Частота аварий"),
    "y3": ("Highest rung of the game,\nall pairs, mean", "Самая высокая ступень за игру,\nвсе пары, среднее"),
    "live3": ("live pairs", "живые пары"),
    "twins3": ("twins", "двойники"),
}
L = {k: v[1] if RU else v[0] for k, v in T.items()}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
})

games = [g for g in pickle.load(open(HERE / "results" / "step5.pkl", "rb"))["games"] if not g["mid"]]


def means(gs):
    return statistics.fmean(g["highest"] for g in gs), statistics.fmean(g["twins"]["T3p"] for g in gs)


def grouped(gs):
    out = defaultdict(list)
    for g in gs:
        out[g["pair"]].append(g)
        out["pool"].append(g)
    return out


def dots(ax, by_pair, title):
    for k, pair in enumerate(reversed(ORDER + ["pool"])):
        live, twin = means(by_pair[pair])
        ax.plot([live, twin], [k, k], color=LINK, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([twin], [k], s=40, facecolor="#fcfcfb", edgecolor=TWIN, linewidth=1.6, zorder=2)
        ax.scatter([live], [k], s=40, color=LIVE, edgecolor="#fcfcfb", linewidth=1.2, zorder=3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(ORDER) + 0.6)
    ax.set_xlim(8.5, 20.5)
    ax.set_xticks(range(10, 21, 2))
    ax.grid(axis="x", color="#ecebe6", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(L["x"])
    ax.set_title(title, loc="left", pad=8)


out = HERE / "figures"
fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 4.9), sharey=True, gridspec_kw={"wspace": 0.12})
dots(a, grouped(games), L["ta"])
dots(b, grouped([g for g in games if g["rate"] == 0.0]), L["tb"])
a.set_yticks(range(len(ORDER) + 1), list(reversed(ORDER + [L["all"]])))
a.get_yticklabels()[0].set_fontweight("bold")
a.scatter([], [], s=40, color=LIVE, label=L["live"])
a.scatter([], [], s=40, facecolor="#fcfcfb", edgecolor=TWIN, linewidth=1.6, label=L["twins"])
fig.subplots_adjust(top=0.8)
fig.legend(loc="center left", bbox_to_anchor=(0.11, 0.955), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.2)
fig.text(0.47, 0.955, "|  " + L["sa"], fontsize=8.5, color=MUTED, va="center")
for ext in ("png", "pdf"):
    fig.savefig(out / f"step5_h1{SUFFIX}.{ext}", bbox_inches="tight")
print("wrote", out / f"step5_h1{SUFFIX}.png")

by_rate = defaultdict(list)
for g in games:
    by_rate[g["rate"]].append(g)
xs = [0, 10, 20]
lv, tw = zip(*(means(by_rate[r]) for r in (0.0, 0.1, 0.2)))
fig, c = plt.subplots(figsize=(5.2, 3.2))
c.plot(xs, tw, color=TWIN, lw=2, zorder=1)
c.scatter(xs, tw, s=40, facecolor="#fcfcfb", edgecolor=TWIN, linewidth=1.6, zorder=2)
c.plot(xs, lv, color=LIVE, lw=2, zorder=1)
c.scatter(xs, lv, s=40, color=LIVE, edgecolor="#fcfcfb", linewidth=1.2, zorder=3)
for x, y_t, y_l in zip(xs, tw, lv):
    c.text(x, y_t + 0.25, f"{y_t:.1f}", ha="center", fontsize=8, color=MUTED)
    c.text(x, y_l - 0.25, f"{y_l:.1f}", ha="center", va="top", fontsize=8, color=LIVE)
c.text(21.5, tw[-1], L["twins3"], va="center", fontsize=8.5, color=MUTED)
c.text(21.5, lv[-1], L["live3"], va="center", fontsize=8.5, color=LIVE)
c.set_xticks(xs, ["0%", "10%", "20%"])
c.set_xlim(-3, 30)
c.set_ylim(11, 17.5)
c.set_xlabel(L["rate"])
c.set_ylabel(L["y3"])
c.spines["left"].set_visible(True)
c.set_title(L["t3"], loc="left", pad=22)
c.text(0, 1.03, L["s3"], transform=c.transAxes, fontsize=8, color=MUTED, va="bottom")
for ext in ("png", "pdf"):
    fig.savefig(out / f"step5_rollback{SUFFIX}.{ext}", bbox_inches="tight")
print("wrote", out / f"step5_rollback{SUFFIX}.png")

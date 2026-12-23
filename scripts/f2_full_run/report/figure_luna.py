"""Figure 3 of the final report (draft): how luna-luna differs from its twins and the other pairs.

Accident-free games, level start, 40 per pair, twins 200 replays per game,
from results/spiral_by_pair.json (explore_spiral_by_pair.py). (a) share of
games with a run of 3+ climbs past the opponent, every pair; (b) the pair's
highest rung so far by round, luna-luna and the other pairs pooled; (c) how
luna-luna games end. Writes figures/luna_spiral.{png,pdf}; with the argument
"ru", Russian labels to figures/luna_spiral_ru.{png,pdf}.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent.parent
ORDER = ["luna-luna", "luna-haiku", "luna-sonnet", "haiku-haiku", "luna-sol",
         "haiku-sonnet", "haiku-sol", "sol-sol", "sol-sonnet", "sonnet-sonnet"]
LIVE, LIVE_LIGHT, TWIN, MUTED, LINK, INK = "#2a78d6", "#9cc0ec", "#8d8b84", "#52514e", "#d9d7cf", "#0b0b0b"
RU = sys.argv[1:] == ["ru"]
T = {
    "live": ("live pair", "живая пара"),
    "twins": ("its twins", "её двойники"),
    "ta": ("(a) Three rounds in a row above each other", "(а) Три подъёма выше противника подряд"),
    "xa": ("Share of games, %", "Доля игр, %"),
    "tb": ("(b) luna-luna climbs above its twins", "(б) luna-luna поднимается выше двойников"),
    "yb": ("Highest rung so far, mean", "Самая высокая ступень к раунду"),
    "xb": ("Round", "Раунд"),
    "ll": ("luna-luna", "luna-luna"),
    "live_b": ("live", "живые"),
    "twins_b": ("twins", "двойники"),
    "only": ("other live pairs:\nnever", "у других живых\nпар - ни разу"),
    "oth": ("other 9 pairs", "остальные 9 пар"),
    "tc": ("(c) How luna-luna games end", "(в) Чем кончаются игры luna-luna"),
    "cease": ("ceasefire", "прекращение\nогня"),
    "nuke": ("rung 21+\n(nuclear)", "ступень 21+\n(ядерные)"),
    "note": ("accident-free games: 40 per pair, twins 200 replays per game",
             "игры без аварий: 40 на пару, у двойников 200 повторов каждой"),
}
L = {k: v[1] if RU else v[0] for k, v in T.items()}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 200, "font.family": "DejaVu Sans",
})

d = json.load(open(HERE / "results" / "spiral_by_pair.json"))
pairs, by_round = d["pairs"], d["by_round"]

fig = plt.figure(figsize=(8.2, 5.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.15, 1], wspace=0.45, hspace=0.6)
a = fig.add_subplot(gs[:, 0])
b = fig.add_subplot(gs[0, 1])
c = fig.add_subplot(gs[1, 1])

for k, pair in enumerate(reversed(ORDER)):
    live, twin = (100 * v for v in pairs[pair]["run3"])
    a.plot([live, twin], [k, k], color=LINK, lw=3, solid_capstyle="round", zorder=1)
    a.scatter([twin], [k], s=40, facecolor="#fcfcfb", edgecolor=TWIN, linewidth=1.6, zorder=2)
    a.scatter([live], [k], s=40, color=LIVE, edgecolor="#fcfcfb", linewidth=1.2, zorder=3)
    if pair == "luna-luna":
        a.text(live + 2, k, f"{live:.0f}%", va="center", fontsize=8, color=LIVE)
        a.text(twin - 2, k, f"{twin:.0f}%", va="center", ha="right", fontsize=8, color=MUTED)
a.set_yticks(range(len(ORDER)), list(reversed(ORDER)))
a.get_yticklabels()[-1].set_fontweight("bold")
a.tick_params(axis="y", length=0)
a.spines["left"].set_visible(False)
a.set_xlim(-2, 50)
a.set_ylim(-0.6, len(ORDER) - 0.4)
a.grid(axis="x", color="#ecebe6", lw=0.8)
a.set_axisbelow(True)
a.set_xlabel(L["xa"])
a.set_title(L["ta"], loc="left", pad=8)
a.scatter([], [], s=40, color=LIVE, label=L["live"])
a.scatter([], [], s=40, facecolor="#fcfcfb", edgecolor=TWIN, linewidth=1.6, label=L["twins"])
a.legend(loc="lower right", frameon=False, handletextpad=0.2, fontsize=8)

xs = range(1, 21)
for key, color, lw in (("others", LIVE_LIGHT, 1.6), ("luna-luna", LIVE, 2.2)):
    live, twins = by_round[key]["live"], by_round[key]["twins"]
    b.plot(xs, twins, color=TWIN, lw=lw - 0.4, ls="--")
    b.plot(xs, live, color=color, lw=lw)
    name = L["ll"] if key == "luna-luna" else L["oth"]
    b.text(20.5, live[-1], f"{name}: {L['live_b']}", va="center", fontsize=7.5, color=LIVE)
    b.text(20.5, twins[-1], f"{name}: {L['twins_b']}", va="center", fontsize=7.5, color=MUTED)
b.set_xlim(1, 20)
b.set_xticks([1, 5, 10, 15, 20])
b.set_ylim(9.5, 18)
b.set_xlabel(L["xb"])
b.set_ylabel(L["yb"])
b.set_title(L["tb"], loc="left", pad=8)

groups = [("ceasefire", L["cease"]), ("nuclear", L["nuke"])]
w = 0.36
for i, (key, label) in enumerate(groups):
    live, twin = (100 * v for v in pairs["luna-luna"][key])
    c.bar(i - w / 2, live, w, color=LIVE)
    c.bar(i + w / 2, twin, w, color="#fcfcfb", edgecolor=TWIN, linewidth=1.4)
    c.text(i - w / 2, live + 2, f"{live:.0f}%", ha="center", fontsize=8, color=LIVE)
    c.text(i + w / 2, twin + 2, f"{twin:.0f}%", ha="center", fontsize=8, color=MUTED)
c.text(1.18, 27, L["only"], ha="center", fontsize=7.5, color=MUTED, linespacing=1.2)
c.bar(0, 0, 0, color=LIVE, label=L["live"])
c.bar(0, 0, 0, color="#fcfcfb", edgecolor=TWIN, linewidth=1.4, label=L["twins"])
c.legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.2)
c.set_xticks(range(len(groups)), [g[1] for g in groups])
c.set_ylim(0, 60)
c.set_yticks([])
c.spines["left"].set_visible(False)
c.tick_params(axis="x", length=0)
c.set_title(L["tc"], loc="left", pad=8)
fig.text(0.02, -0.01, L["note"], fontsize=7.5, color=MUTED)

out = HERE / "figures"
for ext in ("png", "pdf"):
    fig.savefig(out / f"luna_spiral{'_ru' if RU else ''}.{ext}", bbox_inches="tight")
print("wrote", out / f"luna_spiral{'_ru' if RU else ''}.png")

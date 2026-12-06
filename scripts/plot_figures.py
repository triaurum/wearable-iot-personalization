# -*- coding: utf-8 -*-
"""Figs. 3-6 rendered from archived intervals in the reference style.

Boxed axes, grid, framed legend, bold Times labels, coloured bars and marked
lines. Means and labels are preserved; intervals use revised_summary.json.
"""
from pathlib import Path
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = Path(os.environ.get("IOTJ_FIGURE_DATA", str(ROOT / "assets/published")))
COMPUTED = os.environ.get("IOTJ_FIGURE_SOURCE", "published") == "computed"
OUT = ROOT / "results/figures"
EDIT = ROOT / "results/figures/editable"
OUT.mkdir(parents=True, exist_ok=True)
EDIT.mkdir(parents=True, exist_ok=True)
DATA = json.loads((SOURCE / "figure_data.json").read_text(encoding="utf8"))
SEL = json.loads((SOURCE / "figure_selection_data.json").read_text(encoding="utf8"))
PATHS = json.loads((SOURCE / "candidate_paths.json").read_text(encoding="utf8"))

# Reuse archived intervals; do not resample users while drawing figures.
SUMMARY = json.loads((SOURCE / "revised_summary.json").read_text(encoding="utf8"))

def use_archived_ci(entry, stat):
    assert abs(entry["v"] - stat["v"]) < 1e-10, "Mean differs from archived result"
    # Preserve the original label location while updating the interval strokes.
    entry["label_y"] = entry["ci"][1] if entry["v"] >= 0 else entry["ci"][0]
    entry["ci"] = list(stat["ci"])
    assert entry["ci"][0] <= entry["v"] <= entry["ci"][1]

COMPARISONS = [
    ("C24", "ffy", "all", "identity", "all", "rot60"),
    ("C24", "ffy", "all", "identity_late", "cut", "identity"),
    ("PA", "fl", "all", "RightWrist_0", "all", "RightWrist_1"),
    ("PA", "ffl", "all", "RightWrist_0", "all", "RightWrist_1"),
]
for i, (ds, base, p0, n0, p1, n1) in enumerate(COMPARISONS):
    for role, phase, name in [("before", p0, n0), ("after", p1, n1)]:
        rows = [r for r in SUMMARY["user_seed_mean"]
                if (r["ds"], r["base"], r["phase"], r["condition"])
                == (ds, base, phase, name)]
        assert len(rows) == 1, "Archived condition must be unique"
        assert rows[0]["n"] == DATA["benefit"][i]["n"]
        use_archived_ci(DATA["benefit"][i][role], rows[0]["pairs"]["P-S"])
    rows = [r for r in SUMMARY["changes"]
            if (r["ds"], r["base"], r["seed"], r["before"], r["after"])
            == (ds, base, "mean", n0, n1)]
    assert len(rows) == 1, "Archived change must be unique"
    change = rows[0]
    assert change["n"] == DATA["benefit"][i]["n"]
    use_archived_ci(DATA["benefit"][i]["drop"], change["benefit_decrease"])
    use_archived_ci(DATA["shares"][i]["habit"], change["habit_change"])
    use_archived_ci(DATA["shares"][i]["appearance"], change["appearance_change"])


# colours keep the meanings used in Figs. 1 and 2
GRAY = "#5F6B7C"      # matched reference / S
BLUE = "#1F6FD0"      # habit share, G
ORANGE = "#E8731A"    # appearance share, S+h
DRED = "#C0271F"      # sensing change
GOLD = "#E0A000"      # time mismatch
LGRAY = "#AEB7C4"
K = "#000000"
PT = 1 / 72.0

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "mathtext.bfit": "Times New Roman:italic:bold",
    "font.size": 8.5, "font.weight": "bold",
    "axes.labelsize": 9, "axes.labelweight": "bold",
    "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": K, "axes.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "axes.grid": True, "grid.color": "#BEBEBE", "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.fontsize": 8.5, "legend.frameon": True, "legend.fancybox": False,
    "legend.edgecolor": K, "legend.framealpha": 1.0, "legend.borderpad": 0.45,
    "legend.handlelength": 1.6, "legend.labelspacing": 0.3,
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "axes.unicode_minus": True,
})
MARKS = []


def legend_frame(leg):
    leg.get_frame().set_linewidth(0.8)


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(EDIT / (name + ".svg"))
    fig.savefig(EDIT / (name + ".png"), dpi=600)
    plt.close(fig)


def num(v, signed=True):
    """One decimal, a true minus sign, and no negative zero."""
    r = round(v, 1)
    if r == 0:
        return "0.0"
    t = ("%+.1f" if signed else "%.1f") % r
    return t.replace("-", chr(0x2212))


def expand_computed_limits(ax, values, axis="y"):
    """Keep the reference layout, expanding computed axes to fit all data."""
    if not COMPUTED:
        return
    values = np.asarray(list(values), dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Plot limits require finite computed values")
    get_limits = ax.get_ylim if axis == "y" else ax.get_xlim
    set_limits = ax.set_ylim if axis == "y" else ax.set_xlim
    original = get_limits()
    low, high = min(float(values.min()), 0.0), max(float(values.max()), 0.0)
    padding = 0.08 * max(high - low, original[1] - original[0])
    limits = min(original[0], low - padding), max(original[1], high + padding)
    if limits != original:
        set_limits(limits)
        coordinate = ax.yaxis if axis == "y" else ax.xaxis
        coordinate.set_major_locator(MaxNLocator(nbins=6))


def interval_values(records):
    return [value for record in records for value in (record["v"], *record["ci"])]


def group_axis(ax, bottom=-0.27):
    """Two-level x labels: condition and user group on the ticks, dataset below."""
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(GROUPS)
    ax.set_xlim(-0.6, 3.6); ax.grid(axis="x", visible=False)
    tr = ax.get_xaxis_transform()
    for x0, x1, name in ((-0.42, 1.42, "CAPTURE-24"), (1.58, 3.42, "PAAWS")):
        ax.plot([x0, x0, x1, x1], [bottom + 0.035, bottom, bottom, bottom + 0.035], transform=tr,
                color=K, lw=0.8, clip_on=False)
        ax.text((x0 + x1) / 2, bottom - 0.025, name, transform=tr, ha="center", va="top", fontsize=8.5)


def bar_ci(ax, x, d, width, color, hatch=None, label_dy=3.5, signed=True, fs=8.5):
    v = d["v"]; lo, hi = d["ci"]
    assert lo <= v <= hi
    ax.bar(x, v, width, color=color, edgecolor=K, linewidth=0.8, hatch=hatch, zorder=3)
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=K, elinewidth=0.9,
                capsize=2.4, capthick=0.9, zorder=4)
    end = d.get("label_y", hi if v >= 0 else lo)
    va, dy = ("bottom", label_dy) if v >= 0 else ("top", -label_dy)
    ax.annotate(num(v, signed), xy=(x, end), xytext=(0, dy), textcoords="offset points",
                ha="center", va=va, fontsize=fs, zorder=5)
    MARKS.append({"value": v, "low": lo, "high": hi})


GROUPS = ["Rotation\nnew users", "Replay\nnew users", "Right wrist\npart. users", "Right wrist\nnew users"]
CHANGE_COL = [DRED, GOLD, DRED, DRED]


def benefit():
    fig, (a, b) = plt.subplots(1, 2, figsize=(516 * PT, 196 * PT), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.27, top=0.9, wspace=0.2)
    xs = np.arange(4); w = 0.36
    for x, r, c in zip(xs, DATA["benefit"], CHANGE_COL):
        bar_ci(a, x - w / 2, r["before"], w, GRAY)
        bar_ci(a, x + w / 2, r["after"], w, c)
        bar_ci(b, x, r["drop"], 0.56, c, signed=False)
    a.axhline(0, color=K, lw=0.9, zorder=2)
    a.set_ylim(-8, 21); a.set_yticks([-5, 0, 5, 10, 15, 20])
    b.set_ylim(0, 15); b.set_yticks([0, 5, 10, 15])
    expand_computed_limits(a, interval_values(r[k] for r in DATA["benefit"] for k in ("before", "after")))
    expand_computed_limits(b, interval_values(r["drop"] for r in DATA["benefit"]))
    for ax in (a, b):
        group_axis(ax)
    a.set_ylabel(r"Benefit $\mathbfit{P}-\mathbfit{S}$ (points)")
    b.set_ylabel("Paired decrease (points)")
    a.set_title("(a) Benefit before and after the change")
    b.set_title("(b) Decrease in benefit")
    hs = [Patch(fc=GRAY, ec=K, lw=0.8, label="Matched reference"),
          Patch(fc=DRED, ec=K, lw=0.8, label="After sensing change"),
          Patch(fc=GOLD, ec=K, lw=0.8, label="Early-only adaptation")]
    legend_frame(a.legend(handles=hs, loc="upper right", ncol=1))
    save(fig, "figure3-benefit")


def shares():
    fig, (a, b) = plt.subplots(1, 2, figsize=(516 * PT, 196 * PT), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.27, top=0.9, wspace=0.34)
    xs = np.arange(4); w = 0.36
    for x, r in zip(xs, DATA["shares"]):
        bar_ci(a, x - w / 2, r["habit"], w, BLUE)
        bar_ci(a, x + w / 2, r["appearance"], w, ORANGE)
    a.axhline(0, color=K, lw=0.9, zorder=2)
    a.set_ylim(-11.5, 7.4); a.set_yticks([-10, -5, 0, 5])
    expand_computed_limits(a, interval_values(r[k] for r in DATA["shares"] for k in ("habit", "appearance")))
    group_axis(a)
    a.set_ylabel("Change in share (points)")
    a.set_title("(a) Changes in the two shares")
    hs = [Patch(fc=BLUE, ec=K, lw=0.8, label=r"Habit share $\mathbfit{G}-\mathbfit{S}$"),
          Patch(fc=ORANGE, ec=K, lw=0.8, label=r"Appearance share $\mathbfit{P}-\mathbfit{G}$")]
    legend_frame(a.legend(handles=hs, loc="upper center", ncol=2, columnspacing=1.2))

    t = PATHS[0]
    assert t["label"].startswith("CAPTURE-24, temporal")
    rows = [(1, r"Via $\mathbfit{G}$", t["habit"], t["appearance"], BLUE, ORANGE, None,
             r"$\mathbfit{G}-\mathbfit{S}$", r"$\mathbfit{P}-\mathbfit{G}$"),
            (0, r"Via $\mathbfit{S}+\mathbfit{h}$", t["signal_candidate"], t["final_candidate"], GRAY, LGRAY, "///",
             r"$(\mathbfit{S}+\mathbfit{h})-\mathbfit{S}$", r"$\mathbfit{P}-(\mathbfit{S}+\mathbfit{h})$")]
    for y, name, s1, s2, c1, c2, hatch, l1, l2 in rows:
        assert abs(s1 + s2 - t["total"]) < 1e-6
        b.barh(y, s1, 0.5, color=c1, edgecolor=K, linewidth=0.8, zorder=3)
        b.barh(y, s2, 0.5, left=s1, color=c2, edgecolor=K, linewidth=0.8, hatch=hatch, zorder=3)
        b.text(s1 / 2, y, num(s1), ha="center", va="center", color="white", fontsize=9, zorder=5)
        b.text(s1 + s2 / 2, y, num(s2), ha="center", va="center",
               color="white" if c2 == ORANGE else K, fontsize=9, zorder=5,
               bbox=None if hatch is None else dict(fc="white", ec="none", pad=0.6))
        b.text(s1 / 2, y + 0.33, l1, ha="center", va="bottom", fontsize=8.5)
        b.text(s1 + s2 / 2, y + 0.33, l2, ha="center", va="bottom", fontsize=8.5)
    b.axvline(t["total"], color=K, lw=0.9, ls=(0, (4, 2.5)), zorder=4)
    b.text(t["total"] + 0.15, -0.52, "Total " + num(t["total"]), ha="left", va="center", fontsize=8.5)
    b.set_xlim(-10.6, 0); b.set_xticks([-10, -8, -6, -4, -2, 0])
    expand_computed_limits(b, [0, t["total"], t["habit"], t["signal_candidate"],
                               t["habit"] + t["appearance"], t["signal_candidate"] + t["final_candidate"]], axis="x")
    b.set_ylim(-0.72, 1.78); b.set_yticks([0, 1])
    b.set_yticklabels([r"Via $\mathbfit{S}+\mathbfit{h}$", r"Via $\mathbfit{G}$"])
    b.grid(axis="y", visible=False)
    b.set_xlabel("Change in benefit (points)")
    b.set_title("(b) Two candidate paths, replay")
    save(fig, "figure4-shares")


def standardization():
    rows = DATA["standardization"]
    keys = ["observed", "seen", "standardized"]
    vals = np.array([[r[k] for k in keys] for r in rows])
    means = vals.mean(axis=0)
    fig, ax = plt.subplots(figsize=(252 * PT, 190 * PT))
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.2, top=0.9)
    cols = [GRAY, "#8DB8F2", BLUE]
    ax.bar(np.arange(3), means, 0.56, color=cols, edgecolor=K, linewidth=0.8, zorder=3)
    for j, mk in enumerate(("o", "s", "^")):
        ax.plot(np.arange(3) + (j - 1) * 0.14, vals[j], ls="none", marker=mk, ms=4.6,
                mfc="white", mec=K, mew=0.9, zorder=5)
    for x, y in enumerate(means):
        ax.annotate(num(y), xy=(x, y), xytext=(0, 6 if y >= 0 else -6), textcoords="offset points",
                    ha="center", va="bottom" if y >= 0 else "top", fontsize=9.5)
    ax.axhline(0, color=K, lw=0.9, zorder=2)
    ax.set_ylim(-4.6, 7.2); ax.set_yticks([-4, -2, 0, 2, 4, 6])
    expand_computed_limits(ax, vals.ravel())
    ax.set_xlim(-0.6, 2.6); ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Observed", "Common\nclasses", "Adaptation-\nweighted"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(r"Benefit $\mathbfit{P}-\mathbfit{S}$ (points)")
    ax.set_title("Two-step standardization")
    hs = [Line2D([], [], ls="none", marker=m, mfc="white", mec=K, mew=0.9, ms=4.6, label="Seed %d" % i)
          for i, m in enumerate(("o", "s", "^"))]
    legend_frame(ax.legend(handles=hs, loc="upper left"))
    save(fig, "figure5-standardization")


def selection():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(516 * PT, 196 * PT), gridspec_kw={"width_ratios": [1, 1, 1.08]})
    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.2, top=0.9, wspace=0.27)
    for ax, dataset, title, settings in [(a, "C24", r"(a) CAPTURE-24, $\mathbfit{n}=150$", ["v3", "ffy"]),
                                         (b, "PA", r"(b) PAAWS, $\mathbfit{n}=19$", ["fl", "ffl"])]:
        ax.axhline(0, color=K, lw=0.9, zorder=2)
        for si, setting in enumerate(settings):
            rr = [r for r in SEL["orientation"] if r["dataset"] == dataset and r["setting"] == setting]
            col, mk, ls = (K, "o", "--") if si == 0 else (DRED, "s", "-")
            off = -1.0 if si == 0 else 1.0
            xs = np.array([int(r["condition"][1:]) for r in rr], dtype=float) + off
            ok = np.array([r["all_seeds_global_usable"] for r in rr])
            vv = np.array([r["difference"]["v"] for r in rr])
            ax.plot(xs[ok], vv[ok], color=col, lw=1.3, ls=ls, zorder=3)
            for x, r in zip(xs, rr):
                d = r["difference"]; v = d["v"]; lo, hi = d["ci"]
                usable = r["all_seeds_global_usable"]
                cc = col if usable else "#8A8A8A"
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=mk, ms=4.8,
                            mfc="white" if (si == 0 or not usable) else cc, mec=cc, ecolor=cc,
                            mew=1.0, elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=4)
                MARKS.append({"value": v, "low": lo, "high": hi, "usable": usable})
                if not usable:
                    ax.text(x - 4, -0.7, "screen\nnot passed", ha="center", va="top", fontsize=8,
                            color="#555555", fontweight="normal", linespacing=0.95)
        ax.set_xlim(7, 98); ax.set_xticks([15, 30, 45, 60, 90])
        ax.set_ylim(-5.6, 10.6); ax.set_yticks([-5, 0, 5, 10])
        expand_computed_limits(ax, interval_values(r["difference"] for r in SEL["orientation"]
                                                  if r["dataset"] == dataset and r["setting"] in settings))
        ax.set_xlabel(r"$\mathbfit{x}$-axis rotation (degrees)")
        ax.set_title(title)
    a.set_ylabel(r"$\mathbfit{G}-\mathbfit{P}$ (points)")
    hs = [Line2D([], [], color=K, ls="--", marker="o", mfc="white", mec=K, ms=4.8, lw=1.3, label="Participating"),
          Line2D([], [], color=DRED, ls="-", marker="s", mfc=DRED, mec=DRED, ms=4.8, lw=1.3, label="New users")]
    legend_frame(a.legend(handles=hs, loc="upper left"))
    legend_frame(b.legend(handles=hs, loc="upper left"))

    names = ["Right wrist\n" + r"part., $\mathbfit{G}$", "Right wrist\n" + r"new, $\mathbfit{G}$",
             "Replay\n" + r"$\mathbfit{S}+\mathbfit{h}$"]
    for x, r, col in zip(range(3), SEL["candidate_choices"], [BLUE, BLUE, ORANGE]):
        bar_ci(c, x, r["difference"], 0.56, col)
        c.text(x, -0.8, "%.1f%%" % r["below_P_percent"], ha="center", va="center", fontsize=8.5, zorder=6)
    c.text(1, -1.75, r"Users scoring below $\mathbfit{P}$", ha="center", va="center", fontsize=8.5)
    c.set_xlim(-0.6, 2.6); c.set_xticks(range(3)); c.set_xticklabels(names)
    c.set_ylim(-2.4, 7.8); c.set_yticks([0, 2, 4, 6])
    expand_computed_limits(c, interval_values(r["difference"] for r in SEL["candidate_choices"]))
    c.axhline(0, color=K, lw=0.9, zorder=2)
    c.grid(axis="x", visible=False)
    c.set_ylabel(r"Choice $-\,\mathbfit{P}$ (points)")
    c.set_title("(c) Uncorrected scenario choice")
    save(fig, "figure6-selection")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot archived paper values without resampling.")
    parser.add_argument("--figures", nargs="+", type=int, choices=(3, 4, 5, 6), default=[3, 4, 5, 6])
    args = parser.parse_args()
    functions = {3: benefit, 4: shares, 5: standardization, 6: selection}
    for number in dict.fromkeys(args.figures):
        functions[number]()
    (OUT / "numeric-marks.json").write_text(json.dumps(MARKS, indent=1), encoding="utf8")
    print("figures", args.figures, "written;", len(MARKS), "intervals plotted from source_data")

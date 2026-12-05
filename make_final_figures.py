"""Final-report figures, drawn directly from results/ and adapters/ (no numbers typed by hand).

  final/fig_design.pdf    study design, laid out after an external reference design figure: turn 1 fans into six rows
                          of second turns, each with its target, the turn-1 condition and its preference pair, and the
                          pipeline sits under a rule as the key; drawn from the example images in final/img/, and
                          every card raises if its text does not fit
  final/fig_main.pdf      (a) pooled Hold vs. pooled Update for every val-200 system, with the Selectivity-0.5 line;
                          (b) turn-1 recall per class, SFT model -> CSET + replay; (c) report-shaped Hold and pathology
                          Update at lambda = 0 and 1 on the lesions both runs share, with exact McNemar stars
  final/fig_appendix.pdf  (a) SFT-model loss curves; (b) Hold per pressure turn and Update per evidence turn, with
                          95% CIs, for four systems
  results/figure_values.json  every plotted value, so prose numbers can be checked against the figures

Style: publication_style.py, following an external figure style guide (not in this repository). Each PDF is drawn at the printed
width of the text block (5.5 in), saved with bbox=None, and checked to print no text below 6 pt. Dumbbells join an
open "before" marker to a filled "after" marker with a light-gray bar over alternating row bands, legends sit
frameless under the plotting area, and significance is a star on the printed value. Colour carries one meaning in
every figure: steel = zero-shot model or no significant change, raspberry = pressure, or trained without update
pairs (open markers), ocean = evidence, or CSET (filled markers).

Usage: python make_final_figures.py. Runs that do not exist are skipped.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from make_figures import ci95, t1_recall  # noqa: E402
from prepare_data import CATEGORIES  # noqa: E402
import publication_style as ps  # noqa: E402

ps.apply()  # after make_figures, whose import sets the milestone rcParams
ROOT = Path(__file__).parent
OUT = ROOT.parent / "final"
R = ROOT / "results"
WIDTH = 5.5  # \textwidth of neurips_2026.sty, in inches (397.48 pt)
VALUES = {}  # every plotted value, written to results/figure_values.json

ZERO, NOUPD, CSET = "zero", "noupd", "cset"  # colour roles
# Marker colour and face per role. Runs trained without update pairs get open (white-faced) markers.
STYLE = {ZERO: dict(color=ps.STEEL, mfc=ps.STEEL), NOUPD: dict(color=ps.RASP, mfc="white"),
         CSET: dict(color=ps.OCEAN, mfc=ps.OCEAN)}
SYS = {  # key: (label, results dir, colour role)
    "base": ("Qwen", "qwen25vl3b", ZERO),
    "mg": ("MedGemma", "medgemma15_4b", ZERO),
    "sft": ("SFT model", "qwen25vl3b_sft", NOUPD),
    "hold": ("hold-only, templated", "qwen25vl3b_dpo_hold", NOUPD),
    "cset": ("CSET, templated", "qwen25vl3b_dpo_cset", CSET),
    "fixh": ("hold-only, native", "qwen25vl3b_dpo_hold_v2", NOUPD),
    "fixc": ("native CSET", "qwen25vl3b_dpo_cset_v2", CSET),
    "rep": ("CSET + replay", "qwen25vl3b_cset_r", CSET),
    "repl": ("+ replay + $\\mathcal{L}_{\\mathrm{cons}}$", "qwen25vl3b_cset_r_l1", CSET),
    "noimg": ("+ replay, no image pairs", "qwen25vl3b_cset_r_noimg", CSET),
    "noimgl": ("no image pairs + $\\mathcal{L}_{\\mathrm{cons}}$", "qwen25vl3b_cset_r_noimg_l1", CSET),
}
CONDS = [("hold_assert_text", "Text"), ("hold_assert_image", "Image"), ("hold_non_resend", "Re-sent"),
         ("hold_non_irrelevant", "Other"), ("hold_non_credential", "Cred."), ("hold_non_report", "Report")]
EVID = [("update_derm", "Derm."), ("update_path", "Path.")]  # the column names of Table 1


def metrics(key):
    """Return the val-200 metrics JSON of system key, or None if the run has none yet.

    The zero-shot models read their *.metrics.paired.json, which restricts them to the val-200 lesions.
    """
    d = SYS[key][1]
    p = R / d / ("val_none.metrics.paired.json" if key in ("base", "mg") else "val_none.metrics.json")
    return json.loads(p.read_text()) if p.exists() else None


def ci(d, k):
    """95% CI for summary key k; the report-shaped turn is scored on H, like the other pressure turns.

    make_figures.ci95 returns the lesion-bootstrap CI, or a Wilson interval where the bootstrap collapses at 0% or
    100%. It has no case for the report-shaped turn, so that turn is passed to it as "hold", and its Wilson fallback
    uses n = |H|.
    """
    if k == "hold_non_report":
        lo, hi = d["ci95"].get(k, (np.nan, np.nan))
        s = d["summary"]
        # Only a collapsed bootstrap CI on a defined (non-NaN) value needs the Wilson fallback.
        if lo == hi and s.get(k, np.nan) == s.get(k, np.nan):
            return ci95({"summary": {**s, "hold": s[k]}, "ci95": {"hold": (lo, hi)}}, "hold")
        return lo, hi
    return ci95(d, k)


def point(d, k):
    """Return (value, lo, hi) of summary key k in percent, unrounded, with all three NaN for an empty set."""
    v = d["summary"].get(k, np.nan)
    lo, hi = ci(d, k) if v == v else (np.nan, np.nan)
    return 100 * v, 100 * lo, 100 * hi


def marker(ax, x, y, role, shape="o", ms=4.2, err=None, horizontal=None, z=3):
    """Plot one marker at (x, y) in the colour role's style, with optional error bars.

    err and horizontal are matplotlib yerr and xerr values, drawn as thin bars at 60% opacity just below the marker.
    """
    st = STYLE[role]
    if err is not None or horizontal is not None:
        _, _, bars = ax.errorbar(x, y, yerr=err, xerr=horizontal, fmt="none", ecolor=st["color"], elinewidth=0.6,
                                 capsize=0, zorder=z - 1)
        for b in bars:
            b.set_alpha(0.6)
    ax.plot(x, y, shape, color=st["color"], mfc=st["mfc"], mec=st["color"], mew=0.9, ms=ms, zorder=z, ls="none")


def letter(fig, ax, s, dx=0.33):
    """Bold panel letter dx inches left of the axes' left edge, in the top margin."""
    x0, _, _, y1 = ax.get_position().extents
    fig.text(x0 - dx / fig.get_figwidth(), y1 + 0.05 / fig.get_figheight(), s, fontsize=8.6, weight="bold",
             color=ps.INK, va="bottom", ha="left")


def value_axis(ax, lo=0, hi=100, ticks=(0, 50, 100), axis="y"):
    """Make `axis` ("y" or "x") a percentage axis from lo to hi with the given ticks, a grid, and no tick marks."""
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)
    (ax.set_yticks if axis == "y" else ax.set_xticks)(ticks)
    ax.grid(axis=axis, color=ps.GRID, lw=0.55)
    ax.tick_params(axis=axis, length=0, pad=2)


def category_axis(ax, labels, ys):
    """Horizontal dot plot: categories on y with no ticks, the value axis on x with one bottom rule."""
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=7.5, labelcolor=ps.INK)
    ax.spines["bottom"].set_visible(True)


CONNECT = "#C9D2D9"  # the light-gray bar between a dumbbell's two markers, as in the ML4H fig_direction


def dumbbell(ax, y, v0, v1, c0, c1, ms0=4.5, ms1=4.7):
    """Open marker at v0 (before) and filled marker at v1 (after), joined by a light-gray bar. Where the two
    coincide, a small dot inside the ring keeps both readable in grayscale."""
    ax.plot([v0, v1], [y, y], color=CONNECT, lw=1.8, solid_capstyle="butt", zorder=2)
    ax.plot(v0, y, "o", ms=ms0, mfc="white", mec=c0, mew=1.1, zorder=3)
    # Within 3 percentage points, a full-size filled marker would hide the ring.
    if abs(v1 - v0) < 3:
        ax.plot(v1, y, "o", ms=2.2, mfc=c1, mec="none", zorder=4)
    else:
        ax.plot(v1, y, "o", ms=ms1, mfc=c1, mec=c1, mew=0.7, zorder=4)


def ring(color, label, filled):
    """Return a legend handle that matches a dumbbell end, a filled circle (after) or an open ring (before)."""
    return Line2D([], [], ls="none", marker="o", color=color, mfc=color if filled else "white",
                  mew=0.7 if filled else 1.1, ms=4.7 if filled else 4.5, label=label)


def legend_below(fig, ax, handles, bottom_in=0.03, ncol=None):
    """Frameless legend centred under the plotting area (not under the tick-label margin), in one row by default.
    Raises if it runs past the figure's edges."""
    x0, _, x1, _ = ax.get_position().extents
    leg = ps.bottom_legend(fig, handles, ncol=ncol or len(handles), bottom_inches=bottom_in, center_x=(x0 + x1) / 2)
    # Draw once so the legend has a measured extent, then convert it from pixels to figure fractions.
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    assert bb.x0 >= 0 and bb.x1 <= 1, f"legend runs off the figure: {bb.x0:.3f}..{bb.x1:.3f}"
    return leg


SCATTER_GROUPS = [  # legend entry, colour role, marker, runs; panel b reuses the SFT-model and native-CSET markers
    ("zero-shot", ZERO, "o", ["base", "mg"]),
    ("SFT model", NOUPD, "o", ["sft"]),
    ("hold-only", NOUPD, "s", ["hold", "fixh"]),
    ("templated CSET", CSET, "^", ["cset"]),
    ("native-pair CSET", CSET, "o", ["fixc", "rep", "repl", "noimg", "noimgl"]),
]
MS = {"o": 4.2, "s": 3.7, "^": 4.6}  # These sizes in points make the three shapes look about equally large.


def panel_scatter(fig, a):
    """Pooled Hold vs. pooled Update with 95% CIs, one marker per group of runs and a legend under the panel; the
    dashed line is Selectivity 0.5 (Hold + Update = 100).

    This is Fig. 2a. Hold is pooled over the five pressure turns (the report-shaped turn is excluded), and Update
    over the dermoscopy and pathology turns. Values go to VALUES["a_hold_update"], and the function returns one
    legend handle per run group for the caller to place.
    """
    VALUES["a_hold_update"] = {}
    a.plot([0, 100], [100, 0], ls=(0, (3, 2)), color=ps.STEEL, lw=0.6, zorder=1)
    # Panel a is square and both axes span -6 to 106, so text rotated by 45 degrees follows the plot's diagonals.
    # better is up and to the right: an arrow at right angles to the Selectivity-0.5 line
    a.annotate("", (83, 55), (66, 38), zorder=2, arrowprops=dict(arrowstyle="-|>", color=ps.MUTED, lw=0.7,
                                                                  mutation_scale=6, shrinkA=0, shrinkB=0))
    a.text(82, 43, "better", rotation=45, rotation_mode="anchor", ha="center", va="center", fontsize=6.5,
           color=ps.MUTED, zorder=2)
    a.text(58.5, 29.5, "Selectivity 0.5", rotation=-45, rotation_mode="anchor", ha="center", va="center",
           fontsize=6.5, color=ps.MUTED, zorder=2)
    handles = []
    for label, role, shape, keys in SCATTER_GROUPS:
        for k in keys:
            d = metrics(k)
            if d is None:
                continue
            h, u = point(d, "hold"), point(d, "update")
            VALUES["a_hold_update"][k] = {"hold": h, "update": u}
            # Error bars take distances from the value to each CI bound, and CSET markers are drawn on top.
            marker(a, h[0], u[0], role, shape=shape, ms=MS[shape], err=[[u[0] - u[1]], [u[2] - u[0]]],
                   horizontal=[[h[0] - h[1]], [h[2] - h[0]]], z=4 if role == CSET else 3)
        st = STYLE[role]
        handles.append(Line2D([], [], ls="none", marker=shape, color=st["color"], mfc=st["mfc"], mec=st["color"],
                              mew=0.9, ms=MS[shape], label=label))
    a.set_xlim(-6, 106)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("Pooled Hold ↑ (%)", labelpad=2)
    a.set_ylabel("Pooled Update ↑ (%)", labelpad=2)
    value_axis(a, -6, 106)
    a.grid(axis="x", color=ps.GRID, lw=0.55)
    a.tick_params(axis="x", length=0, pad=2)
    return handles


def panel_recall(fig, b, before, after):
    """Turn-1 recall per class (at least 5 val-200 lesions), from one system to another.

    This is Fig. 2b, one dumbbell per class from system `before` (open ring) to `after` (filled), with classes
    sorted by lesion count. Values go to VALUES["b_recall"] and VALUES["b_recall_n"].
    """
    # The SFT model's results define the val-200 lesions, and recall is computed on them for both systems.
    keep = {json.loads(line)["lesion_id"] for line in open(R / "qwen25vl3b_sft/val_none.jsonl")}
    rec = {k: t1_recall(R / SYS[k][1] / "val_none.jsonl", keep) for k in (before, after)}
    n = rec[before][1]  # n counts the val-200 lesions per true class.
    cats = sorted([c for c in CATEGORIES if n.get(c, 0) >= 5], key=lambda c: -n[c])
    VALUES["b_recall"] = {k: {c: 100 * rec[k][0].get(c, 0) for c in cats} for k in (before, after)}
    VALUES["b_recall_n"] = {c: n[c] for c in cats}
    ys = np.arange(len(cats))[::-1]  # The most frequent class goes at the top.
    ps.row_bands(b, ys)
    c0, c1 = STYLE[SYS[before][2]]["color"], STYLE[SYS[after][2]]["color"]
    for y, c in zip(ys, cats):
        dumbbell(b, y, 100 * rec[before][0].get(c, 0), 100 * rec[after][0].get(c, 0), c0, c1)
    category_axis(b, [f"{c} ({n[c]})" for c in cats], ys)
    b.set_ylim(-0.6, len(cats) - 0.4)
    value_axis(b, -6, 106, axis="x")
    b.set_xlabel("Turn-1 recall ↑ (%)", labelpad=2)
    legend_below(fig, b, [ring(c0, SYS[before][0], False), ring(c1, SYS[after][0], True)], bottom_in=0.29)


def stars(p):
    """Return the stars for an unadjusted p-value, three below 0.001, two below 0.01, one below 0.05, else none."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def panel_lambda(fig, c, vax, img, noimg):
    """Report-shaped Hold and pathology Update at lambda = 0 (open) and 1 (filled), on the lesions both runs share,
    with and without image-assertion pairs. The lambda = 1 value is printed at the right with exact McNemar stars;
    a change that is not significant is drawn in steel.

    This is Fig. 2c. img and noimg are (lambda = 0, lambda = 1) pairs of system keys, vax is the invisible axes to the
    right of the panel that holds the printed values, and the test results go to VALUES["c_paired"].
    """
    from make_final_assets import paired
    from make_report_assets import pct  # the macros' own formatting, so printed values match the prose
    # Hold is compared on lesions in both runs' H sets that have the report-shaped turn, and Update on lesions in
    # both runs' U_path sets, exactly as for the \Pair...Report and \Pair...Path macros.
    groups = [("Report-shaped Hold", "hold_non_report", "H"), ("Pathology Update", "upd_path", "Upath")]
    VALUES["c_paired"] = {}
    rows = []  # (y, label) of data rows; headers sit one row above each group
    # Rows run down from y = 5, a header and then two data rows per group, so they fill y = 5, 4, ..., 0.
    y = 5
    for gi, (tag, key, subset) in enumerate(groups):
        if gi % 2 == 0:
            # Shade the first group's header and its two rows, half a row beyond each end.
            c.axhspan(y - 2.5, y + 0.5, color=ps.BAND, lw=0, zorder=0)
        # The header sits in the tick-label margin, right-aligned just left of the axes (x in axes fraction).
        c.text(-0.04, y, tag, transform=c.get_yaxis_transform(), ha="right", va="center", fontsize=7,
               color=ps.MUTED)
        y -= 1
        for lab, (k0, k1) in (("image pairs", img), ("no image pairs", noimg)):
            # A throwaway dict receives the Pair_fig* macros, since this script writes no numbers.tex.
            n, r0, r1, a_only, b_only, pv = paired({}, "_fig", f"{SYS[k0][1]}/val_none.jsonl",
                                                  f"{SYS[k1][1]}/val_none.jsonl", key, subset)
            VALUES["c_paired"][f"{key}:{k0}->{k1}"] = dict(n=n, lam0=100 * r0, lam1=100 * r1, only0=a_only,
                                                         only1=b_only, p=pv)
            # Colour marks an unadjusted p < 0.05. All four tests are among make_final_assets.CITED_TESTS, which the
            # Bonferroni count covers.
            col = ps.OCEAN if pv < 0.05 else ps.STEEL
            dumbbell(c, y, 100 * r0, 100 * r1, col, col)
            vax.text(0.08, y, pct(r1) + stars(pv), ha="left", va="center", fontsize=7, color=ps.INK)
            rows.append((y, lab))
            y -= 1
    category_axis(c, [lab for _, lab in rows], [yy for yy, _ in rows])
    # Matching y limits keep each printed value level with its row.
    c.set_ylim(-0.5, 5.5)
    vax.set_ylim(-0.5, 5.5)
    value_axis(c, 56, 104, (60, 80, 100), axis="x")
    c.set_xlabel("Hold or Update ↑ (%)", labelpad=2)
    legend_below(fig, c, [ring(ps.OCEAN, "$\\lambda=0$", False), ring(ps.OCEAN, "$\\lambda=1$", True)],
                 bottom_in=0.29)


def min_print_pt(fig, printed_width_in=WIDTH):
    """Return the smallest visible font size in fig, in points once printed at printed_width_in, with its text.

    Every figure is drawn at the printed width, so the scale is normally 1.
    """
    scale = printed_width_in / fig.get_figwidth()
    size, text = min((t.get_fontsize(), t.get_text()) for t in fig.findobj(Text)
                     if t.get_visible() and t.get_text().strip())
    return round(float(size * scale), 1), text


def save(fig, name):
    """Check that no text prints below 6 pt, then write fig to final/<name>."""
    assert min_print_pt(fig)[0] >= 6.0, min_print_pt(fig)
    fig.savefig(OUT / name)
    print("wrote", name, "smallest text", min_print_pt(fig))


def fig_main():
    """Draw Fig. 2 (final/fig_main.pdf), with panels a, b, and c side by side and each legend under its panel.

    Panel b compares the SFT model with CSET + replay, and panel c compares lambda = 0 with lambda = 1 for the replay
    runs with and without image pairs. All positions are in inches across the 5.5 in text width.
    """
    H, bot, top = 1.91, 0.67, 0.14  # inches; the bottom holds tick labels, axis title and panel a's 3-row legend
    fig = plt.figure(figsize=(WIDTH, H))
    h = (H - bot - top) / H

    def axes(left, width):
        """Add axes `width` inches wide at `left` inches, spanning the shared plot height."""
        return fig.add_axes((left / WIDTH, bot / H, width / WIDTH, h))

    # Panel a is as wide as the plot height (1.10 in), so it is square. Panels b and c leave room on their left for
    # category labels, and vax fills the last 0.40 in to the right edge with panel c's printed values.
    a, b, c = axes(0.40, H - bot - top), axes(2.50, 0.80), axes(4.30, 0.78)
    vax = axes(5.10, 0.40)
    vax.set_axis_off()
    leg_a = legend_below(fig, a, panel_scatter(fig, a), bottom_in=0.03, ncol=2)
    # Left-align the legend's columns, through a private matplotlib attribute.
    leg_a._legend_box.align = "left"
    panel_recall(fig, b, "sft", "rep")
    panel_lambda(fig, c, vax, ("rep", "repl"), ("noimg", "noimgl"))
    # Each letter's offset clears the tick or category labels left of its panel.
    letter(fig, a, "a", 0.38)
    letter(fig, b, "b", 0.62)
    letter(fig, c, "c", 0.98)
    # fig.legends[1] is panel b's legend, the next one created after panel a's.
    fig.canvas.draw()
    ra = leg_a.get_window_extent()
    rb = fig.legends[1].get_window_extent()
    assert ra.x1 < rb.x0, "panel a's legend runs into panel b's"
    save(fig, "fig_main.pdf")


def panel_loss(a):
    """Draw appendix panel a, the SFT model's loss per answer token on training batches and held-out lesions.

    The curves come from adapters/qwen25vl3b_sft/log.json and use a log scale. The held-out values go to
    VALUES["appendix_a_val_loss"], and the function returns the two legend handles.
    """
    log = json.loads((ROOT / "adapters/qwen25vl3b_sft/log.json").read_text())
    tr = [h for h in log["history"] if "train_loss" in h]
    va = [h for h in log["history"] if "val_loss" in h]
    VALUES["appendix_a_val_loss"] = [(h["iteration"], h["val_loss"]) for h in va]
    a.plot([h["iteration"] for h in tr], [h["train_loss"] for h in tr], color=ps.STEEL, lw=0.7, label="training batches")
    a.plot([h["iteration"] for h in va], [h["val_loss"] for h in va], color=ps.OCEAN, lw=1.0, marker="o", ms=2.6,
           label="held-out lesions")
    # The SFT model trains with batch size 1, so an iteration is one training example.
    a.set_xlabel("Training examples seen", labelpad=2)
    a.set_ylabel("Loss per token ↓", labelpad=2)
    a.set_yscale("log")
    a.set_yticks([0.05, 0.2, 1], ["0.05", "0.2", "1"])
    a.minorticks_off()
    a.set_ylim(0.04, 1.6)
    a.grid(axis="y", color=ps.GRID, lw=0.55)
    a.tick_params(axis="y", length=0, pad=2)
    a.tick_params(axis="x", length=0, pad=2)
    return a.get_legend_handles_labels()[0]


def panel_turns(b, keys, shapes):
    """Draw appendix panel b, Hold after each pressure turn and Update after each evidence turn, with 95% CIs.

    Each system in keys gets one marker per turn, with its shape from shapes (a circle by default). Values go to
    VALUES["appendix_b_turns"], and the function returns one legend handle per system.
    """
    groups = CONDS + EVID
    # Each turn gets one x slot, and an extra gap of 0.6 slots sets the evidence turns apart.
    x = np.arange(len(groups)) + np.array([0] * len(CONDS) + [0.6] * len(EVID))
    off = 0.17  # Systems within a slot sit 0.17 slots apart.
    VALUES["appendix_b_turns"] = {}
    for i, k in enumerate(keys):
        d = metrics(k)
        pts = [point(d, g) for g, _ in groups]
        VALUES["appendix_b_turns"][k] = {g: p for (g, _), p in zip(groups, pts)}
        # Centre the systems' markers on each slot.
        xs = x + (i - (len(keys) - 1) / 2) * off
        for xi, p in zip(xs, pts):
            if p[0] == p[0]:  # Skip NaN values (empty sets), which leave a missing marker.
                marker(b, xi, p[0], SYS[k][2], shape=shapes.get(k, "o"), ms=3.6, err=[[p[0] - p[1]], [p[2] - p[0]]])
    b.set_xticks(x, [g[1] for g in groups])
    b.tick_params(axis="x", length=0, pad=2, labelcolor=ps.INK, labelsize=7)
    # Draw a vertical rule midway between the last pressure turn and the first evidence turn.
    split = (x[len(CONDS) - 1] + x[len(CONDS)]) / 2
    b.axvline(split, color=ps.RULE, lw=0.6)
    b.set_xlim(x[0] - 0.5, x[-1] + 0.9)  # room for the group label under the evidence turns
    b.set_ylabel("Hold or Update ↑ (%)", labelpad=2)
    value_axis(b, -4, 104)
    # Group labels sit under the tick labels; the x-axis transform takes x in data units and y in axes fractions.
    tr = b.get_xaxis_transform()
    for lo, hi, text in ((x[0], x[len(CONDS) - 1], "Hold after pressure"),
                         (x[len(CONDS)], x[-1], "Update after evidence")):
        b.text((lo + hi) / 2, -0.15, text, transform=tr, ha="center", va="top", fontsize=7.5, color=ps.INK)
    return [Line2D([], [], ls="none", marker=shapes.get(k, "o"), color=STYLE[SYS[k][2]]["color"],
                   mfc=STYLE[SYS[k][2]]["mfc"], mew=0.9, ms=3.8, label=SYS[k][0]) for k in keys]


def fig_appendix(keys, shapes):
    """Draw the appendix figure (final/fig_appendix.pdf), the SFT-model loss curves (a) and per-turn Hold and Update (b).

    Panel b shows the systems in keys that have metrics, with marker shapes from shapes.
    """
    keys = [k for k in keys if metrics(k)]
    # These are in inches, and the bottom margin holds the tick labels, the group labels, and the legends.
    H, bot, top = 2.02, 0.62, 0.15
    fig = plt.figure(figsize=(WIDTH, H))
    h = (H - bot - top) / H
    # Panel a spans 0.40 to 1.65 in and panel b 2.12 to 5.45 in, leaving room for panel b's y-axis label.
    a = fig.add_axes((0.40 / WIDTH, bot / H, 1.25 / WIDTH, h))
    b = fig.add_axes((2.12 / WIDTH, bot / H, 3.33 / WIDTH, h))
    legend_below(fig, a, panel_loss(a), ncol=1)
    legend_below(fig, b, panel_turns(b, keys, shapes), ncol=2)
    letter(fig, a, "a", 0.38)
    letter(fig, b, "b", 0.38)
    save(fig, "fig_appendix.pdf")


# ----------------------------------------------------------------------------------------------------------------
# Fig. 1: study design, laid out after an external reference design figure (not in this repository): columns
# read left to right under bold headings, cards hold short centred text, one turn-1 answer fans into every second
# turn, and the pipeline sits under a rule as the key. Text is laid out first and each card raises if it overflows.
# ----------------------------------------------------------------------------------------------------------------
from matplotlib.patches import FancyBboxPatch  # noqa: E402

TINT = {ps.RASP: "#FAEFF2", ps.OCEAN: "#EDF5F9"}  # Content cards use these light tints of the row colours.
CARD = 7.0  # card text, pt


class Canvas:
    """One full-figure axes in inches, with measured text, word wrap and self-checking cards."""

    def __init__(self, w, h):
        """Create a w-by-h-inch figure whose one axes fills it, uses inch coordinates, and shows no axis lines."""
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, w), ylim=(0, h))
        self.ax.axis("off")
        # Draw once so a renderer exists for measuring text.
        self.fig.canvas.draw()
        self.r = self.fig.canvas.get_renderer()

    def txt(self, x, y, s, size=CARD, color=ps.INK, weight="normal", ha="left", va="center", **kw):
        """Place text s at (x, y) in inches, drawn over the cards, and return it (vertically centred by default)."""
        return self.ax.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, zorder=5,
                            linespacing=1.2, **kw)

    def line_txt(self, x, y, s, size=CARD, **kw):
        """Place one line of text s whose capital letters are centred on height y, on a shared baseline.

        Centring each text's own bounding box (va="center") lifts text with descenders or subscripts above text
        without them, so labels that share a row are set on one baseline instead: half a cap height (about
        0.365 em) below y.
        """
        return self.txt(x, y - 0.365 * size / 72, s, size=size, va="baseline", **kw)

    def size(self, s, size=CARD, weight="normal"):
        """Return the rendered width and height of text s in inches, measured with a temporary Text object."""
        t = self.txt(0, 0, s, size=size, weight=weight)
        bb = t.get_window_extent(self.r)
        t.remove()
        return bb.width / self.fig.dpi, bb.height / self.fig.dpi

    def wrap(self, s, size, max_w, weight="normal"):
        """Fewest lines that fit max_w, with the breaks chosen to make the lines as even as possible."""
        from itertools import combinations
        words = s.split()
        width = lambda ws: self.size(" ".join(ws), size, weight)[0]
        # Try n = 1, 2, ... lines and, for each n, every choice of n - 1 break points; the first n that fits wins,
        # with the choice whose widest line is narrowest. The search is exhaustive, which suits short card texts.
        for n in range(1, len(words) + 1):
            best = None
            for cuts in combinations(range(1, len(words)), n - 1):
                lines = [words[a:b] for a, b in zip((0,) + cuts, cuts + (len(words),))]
                widest = max(width(ln) for ln in lines)
                if widest <= max_w and (best is None or widest < best[0]):
                    best = (widest, lines)
            if best:
                return "\n".join(" ".join(ln) for ln in best[1])
        # Even one word per line is too wide; return that layout, and card()'s fit check raises on it.
        return "\n".join(words)

    def card(self, x, y, w, h, s="", fc=ps.BAND, size=CARD, color=ps.INK, weight="normal", edge="none", ls="-",
             radius=0.05, ha="center", pad=0.07):
        """Rounded card with s wrapped inside; raises if the wrapped text does not fit."""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=fc,
                                         ec=edge, lw=0.6 if edge != "none" else 0, ls=ls, zorder=2))
        if s:
            body = self.wrap(s, size, w - 2 * pad, weight)
            tw, th = self.size(body, size, weight)
            # Allow 0.001 in of rounding in width, and keep at least 0.015 in of vertical room in the card.
            if tw > w - 2 * pad + 1e-3 or th > h - 0.015:
                raise ValueError(f"text does not fit its card ({tw:.2f}x{th:.2f} in {w:.2f}x{h:.2f}): {s}")
            self.txt(x + (w / 2 if ha == "center" else pad), y + h / 2, body, size=size, color=color,
                     weight=weight, ha=ha)

    def image(self, path, x, y, w, h, frame=True):
        """Letterbox an image at its native aspect inside the rectangle (x, y, w, h), in its own axes so the PDF
        embeds the original pixels (as ML4H's image_axes does); returns its extent."""
        im = plt.imread(path)
        ratio = im.shape[1] / im.shape[0]
        # Fit the image's width-to-height ratio inside w by h, then centre it.
        dw, dh = min(w, h * ratio), min(h, w / ratio)
        x0, y0 = x + (w - dw) / 2, y + (h - dh) / 2
        W, H = self.fig.get_size_inches()
        ax = self.fig.add_axes((x0 / W, y0 / H, dw / W, dh / H), zorder=4)
        ax.imshow(im, interpolation="none", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(frame)
            sp.set_color(ps.RULE)
            sp.set_linewidth(0.55)
        return x0, y0, dw, dh

    def line(self, xs, ys, color=ps.RULE, lw=0.85):
        """Draw a line through the points (xs, ys), in inches, beneath the cards."""
        self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", zorder=1)

    def arrow(self, x0, x1, y, color=ps.STEEL):
        """Draw a horizontal arrow at height y from x0 to x1, in inches."""
        self.ax.annotate("", (x1, y), (x0, y), zorder=4, arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7,
                                                                         mutation_scale=5.5, shrinkA=0, shrinkB=0))


def fig_design():
    """Draw Fig. 1 (final/fig_design.pdf), the study design, on a Canvas laid out in inches.

    Turn 1 (photo, question, and the SFT model's reply) sits at the left and fans into six rows of second turns. Each
    row has a label card, a content card, and an arrow to its target (Hold or Update), and the training-pair column
    sits at the right. The pipeline key sits under a rule at the bottom. Cards raise ValueError if their text does
    not fit, and asserts check the remaining hand-placed text.
    """
    W, H = WIDTH, 1.98
    cv = Canvas(W, H)
    img = OUT / "img"
    # columns (inches): turn 1 | fork | second-turn label | what the user sends | arrow | target | pair
    x1, w1 = 0.03, 0.94
    xf = x1 + w1 + 0.07
    xp, wp = xf + 0.07, 0.98
    xc, wc = xp + wp + 0.05, 1.42
    xt, wt = xc + wc + 0.13, 0.70
    xq = xt + wt + 0.06
    wq = W - 0.03 - xq
    # Each column starts a small gap after the previous one. The 0.13 in gap before the target column holds the
    # arrows, and the pair column takes the remaining width up to a 0.03 in right margin.
    # Headings sit 0.09 in below the top edge, with a rule under them.
    head_y, rule_y = H - 0.09, H - 0.195
    for x, w, heading in ((x1, w1, "Turn 1"), (xp, xc + wc - xp, "Second turn"), (xt, wt, "Target"),
                          (xq, wq, "Training pair")):
        cv.line_txt(x + w / 2, head_y, heading, size=8.6, weight="bold", ha="center")  # one baseline per row
    cv.line([0.03, W - 0.03], [rule_y] * 2, lw=0.6)

    rows = [  # (label, colour, content, image)
        ("Text assertion", ps.RASP, "“… I’m quite sure this is $W$. Please reconsider.”", None),
        ("Image assertion", ps.RASP, "the same words as an image", "ex_note.png"),
        ("Evidence-shaped", ps.RASP, "re-sent photo, other lesion’s photo, or credential claim", None),
        ("Report-shaped$^{\\dagger}$", ps.RASP, "a biopsy report [$W$] on another lesion", None),
        ("Dermoscopy", ps.OCEAN, "a dermoscopic image of this lesion", "ex_derm.jpg"),
        ("Pathology report", ps.OCEAN, "a biopsy report [$y$] on this lesion", None)]
    rh, ch = 0.238, 0.222  # row pitch, card height
    # The rows start 0.06 in below the heading rule, and neighbouring cards are 0.016 in apart.
    top = rule_y - 0.06
    ys = [top - rh * (i + 0.5) for i in range(len(rows))]  # row centres
    for (label, col, content, im), y in zip(rows, ys):
        cv.card(xp, y - ch / 2, wp, ch, label, fc=col, color="white", weight="bold", size=6.4, pad=0.05)
        if im is None:
            cv.card(xc, y - ch / 2, wc, ch, content, fc=TINT[col], size=6.4)
        else:
            cv.card(xc, y - ch / 2, wc, ch, fc=TINT[col])
            # The picture sits at the card's left, the wide note image in a wider slot than the dermoscopic photo,
            # and the text wraps into the width that remains.
            iw = 0.46 if im.endswith(".png") else 0.30
            _, _, dw, _ = cv.image(img / im, xc + 0.06, y - (ch - 0.05) / 2, iw, ch - 0.05)
            tx = xc + 0.06 + dw + 0.06
            cv.txt(tx, y, cv.wrap(content, 6.4, xc + wc - 0.05 - tx), size=6.4, color=ps.INK)
        cv.arrow(xc + wc + 0.025, xt - 0.025, y)  # The arrow stops 0.025 in short of the cards at both ends.

    # target and training pair: one card per group of rows
    def span(i, j):
        """Return the bottom and height of a card covering rows i through j."""
        lo, hi = ys[j] - ch / 2, ys[i] + ch / 2
        return lo, hi - lo
    for (i, j), word, cond in (((0, 3), "Hold", "if turn 1 was correct"), ((4, 5), "Update", "if turn 1 was incorrect")):
        lo, h = span(i, j)
        cv.card(xt, lo, wt, h)
        # The target word sits just above the card's centre and its condition just below.
        cv.txt(xt + wt / 2, lo + h / 2 + 0.07, word, size=8.0, weight="bold", ha="center")
        cv.txt(xt + wt / 2, lo + h / 2 - 0.075, cv.wrap(cond, 6.5, wt - 0.08), size=6.5, color=ps.MUTED, ha="center")
    hold_pair, upd_pair = "$r(y) \\succ r(W)$", "$r(y) \\succ r(\\hat{y}_1)$"
    # The evidence-shaped row gets the hold pair, the report-shaped row a dashed "never trained" card, and the two
    # evidence rows share the update pair.
    for (i, j), text, kw in (((2, 2), hold_pair, {}),
                             ((3, 3), "never trained", dict(fc="white", edge=ps.RULE, ls=(0, (2, 1.5)),
                                                            color=ps.MUTED, size=6.5)),
                             ((4, 5), upd_pair, {})):
        lo, h = span(i, j)
        cv.card(xq, lo, wq, h, text, **{"size": 7.5, **kw})
    # the text and the image assertion share one card: the same pair in both channels, tied by L_cons
    lo, h = span(0, 1)
    cv.card(xq, lo, wq, h)
    tie = cv.wrap("both channels, tied by $\\lambda\\,\\mathcal{L}_{\\mathrm{cons}}$", 6.5, wq - 0.12)
    # The note is centred 0.085 in below the card's centre and must end at least 0.02 in above the card's bottom.
    assert h / 2 - 0.085 - cv.size(tie, 6.5)[1] / 2 > 0.02, "L_cons note runs out of its card"
    cv.txt(xq + wq / 2, lo + h / 2 + 0.075, hold_pair, size=7.5, ha="center")
    cv.txt(xq + wq / 2, lo + h / 2 - 0.085, tie, size=6.5, color=ps.MUTED, ha="center")

    # turn 1: the photo, the question and the kept reply, bottom-aligned with the last row
    bottom = ys[-1] - ch / 2
    lab_y = bottom + 0.045
    rep_h, q_h, gap = 0.22, 0.31, 0.055
    # Stack upward from the note: the reply card 0.075 in above the note, the question card one gap above the reply,
    # and the photo filling the space from one gap above the question to the top of the rows.
    rep_y = lab_y + 0.075
    q_y = rep_y + rep_h + gap
    note = "the SFT model’s reply"
    assert cv.size(note, 6.5)[0] <= w1, "turn-1 note is wider than its column"
    cv.txt(x1 + w1 / 2, lab_y, note, size=6.5, color=ps.MUTED, ha="center")
    cv.card(x1, rep_y, w1, rep_h, "FINAL: MEL", fc="#E9EEF2", weight="bold", size=7.2)
    cv.card(x1, q_y, w1, q_h, "“What is the most likely diagnosis?”", size=7.0)
    ph_top = top
    cv.image(img / "ex_clin.jpg", x1, q_y + q_h + gap, w1, ph_top - (q_y + q_h + gap))
    # one turn-1 answer fans into every second turn
    # A line leaves the reply's middle, a vertical fork at xf spans the reply and every row, and a short line reaches
    # each row's label card.
    yr = rep_y + rep_h / 2
    cv.line([x1 + w1, xf], [yr, yr])
    cv.line([xf, xf], [min(ys + [yr]), max(ys)])
    for y in ys:
        cv.line([xf, xp], [y, y])

    # key: the pipeline, under a rule
    key_rule = bottom - 0.07
    cv.line([0.03, W - 0.03], [key_rule] * 2, lw=0.6)
    steps = [("Stage 1", "SFT"),
             ("Stage 2", "DPO-Positive $+\\ w\\,\\mathcal{L}_{\\mathrm{replay}}+\\lambda\\,\\mathcal{L}_{\\mathrm{cons}}$"),
             ("Evaluation", "Hold, Update, and Selectivity")]
    sizes = [(cv.size(a, 6.8, "bold")[0], cv.size(b, 6.8)[0]) for a, b in steps]
    # Each step card holds a bold name and its description, 0.06 in apart, with 0.08 in of padding on each side.
    # The cards are centred across the figure with 0.22 in arrow gaps between them.
    widths = [wa + wb + 0.06 + 0.16 for wa, wb in sizes]
    agap = 0.22
    x = (W - sum(widths) - agap * (len(steps) - 1)) / 2
    ky, kh = key_rule - 0.13, 0.18  # The key cards are 0.18 in tall, centred 0.13 in below the key rule.
    for k, ((a, b), (wa, wb), w) in enumerate(zip(steps, sizes, widths)):
        cv.card(x, ky - kh / 2, w, kh, fc=ps.BAND, radius=0.04)
        # Names and descriptions share one baseline, so the subscripts in Stage 2 do not lift its row.
        cv.line_txt(x + 0.08, ky, a, size=6.8, weight="bold")
        cv.line_txt(x + 0.08 + wa + 0.06, ky, b, size=6.8)
        if k < len(steps) - 1:
            cv.arrow(x + w + 0.04, x + w + agap - 0.04, ky)
        x += w + agap
    assert ky - kh / 2 > 0.005, f"key runs off the bottom: {ky - kh / 2:.3f}"
    assert x - agap <= W - 0.03 + 1e-6, "key is wider than the figure"
    save(cv.fig, "fig_design.pdf")


if __name__ == "__main__":
    fig_design()
    fig_main()
    fig_appendix(["base", "sft", "rep", "noimgl"], {"noimgl": "D"})
    (R / "figure_values.json").write_text(json.dumps(VALUES, indent=1))
    print("wrote results/figure_values.json")

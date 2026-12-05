"""Publication style for the final-report figures: a palette, matplotlib defaults, and small layout helpers.

Only the final figures (make_final_figures.py) use this module, so the milestone figures keep their own style. Those
figures use apply(), the colors, row_bands(), and bottom_legend(). The other helpers are not used by the CSET
figures.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# INK colors the main text, MUTED secondary text such as x tick labels, RULE the spines and separating rules, GRID
# the gridlines, and BAND the row shading and plain cards. RASP (raspberry) marks pressure or runs trained without
# update pairs, OCEAN marks evidence or CSET runs, and STEEL (gray) marks zero-shot models and changes that are not
# significant.
INK = "#202C36"
MUTED = "#596673"
RULE = "#CED5DA"
GRID = "#E8EDF0"
BAND = "#F5F7F9"
RASP = "#A8324A"
OCEAN = "#12719E"
STEEL = "#87939F"
# Colors and light tints per input channel. The CSET figures do not use them.
CH = {"text": RASP, "image": OCEAN, "audio": "#B0762A"}
CH_TINT = {"text": "#FAEFF2", "image": "#EDF5F9", "audio": "#FAF3E8"}


def apply():
    """Set the matplotlib defaults shared by every publication figure: fonts, colors, line
    widths, and tick style.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        # Use sans-serif math, so symbols such as lambda match the Arial text.
        "mathtext.fontset": "stixsans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": True,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 2.5,
        # Draw no y tick marks, because category labels sit beside shaded row bands.
        "ytick.major.size": 0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        # Figures preview at 160 dpi on screen, and any rasterized content in a saved file uses 600 dpi.
        "figure.dpi": 160,
        "savefig.dpi": 600,
        # Save the figure at exactly its set size (no tight bounding box), so it prints at the text width.
        "savefig.bbox": None,
        "savefig.pad_inches": 0,
        # Embed TrueType (Type 42) fonts instead of Type 3 fonts, so PDF text stays editable and searchable.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Keep editable, searchable SVG text. The PDF embeds its fonts.
        "svg.fonttype": "none",
        # A fixed salt makes SVG element ids, and so the saved files, identical between runs.
        "svg.hashsalt": "ml4h-publication-figures-v1",
        "lines.solid_capstyle": "round",
        "hatch.linewidth": 0.4,
    })


def label(fig, x, y, text, size=8, color=INK, weight="normal", **kwargs):
    """Place vertically centered figure-level text at (x, y) in figure coordinates."""
    return fig.text(x, y, text, fontsize=size, color=color,
                    weight=weight, va="center", **kwargs)


def format_half_up(value, places=2, *, signed=False, percent=False):
    """Format presentation values, leaving all plotted data unrounded.

    Fractions retain exact count-based rates. Other values use their decimal
    representation, avoiding Decimal(float)'s binary floating-point artifacts.
    Scale percentages before quantizing, and suppress a rounded negative zero.
    """
    with localcontext() as context:
        # 50 significant digits keep a Fraction's quotient exact well past any displayed place.
        context.prec = 50
        number = (Decimal(value.numerator) / Decimal(value.denominator)
                  if isinstance(value, Fraction) else Decimal(str(value)))
        if percent:
            number *= 100
        # Decimal(1).scaleb(-places) is 10**-places, the step to round to.
        rounded = number.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        if rounded == 0:
            rounded = rounded.copy_abs()
        return format(rounded, f"{'+' if signed else ''}.{places}f") + ("%" if percent else "")


def column_label(fig, x, y, text, color=INK):
    """Bold, centered column header at (x, y) in figure coordinates."""
    label(fig, x, y, text, size=8.6, weight="bold", color=color, ha="center")


def row_bands(ax, ys, groups=None):
    """Shade alternating model groups (or rows) on `ax` and draw rules between groups.

    `ys` holds the row centers in data units, one unit apart and decreasing from the top row. Each group is a
    (name, start, end) slice of `ys`, with `end` exclusive.
    """
    if groups:
        for i, (_, start, end) in enumerate(groups):
            if i % 2 == 0:
                # Extend just under half a row pitch past the group's top and bottom rows.
                ax.axhspan(ys[end - 1] - .49, ys[start] + .49,
                           color=BAND, lw=0, zorder=0)
        for _, _, end in groups[:-1]:
            # The rule sits half a row below the group's last row, midway to the next group.
            ax.axhline(ys[end - 1] - .5, color=RULE, lw=.45, zorder=1)
    else:
        for i, y in enumerate(ys):
            if i % 2 == 0:
                ax.axhspan(y - .48, y + .48, color=BAND, lw=0, zorder=0)


def rate_axis(ax, maximum, ticks):
    """Format `ax` as a rate axis from 0 to `maximum` with the given ticks and a vertical
    grid.
    """
    ax.set_xlim(0, maximum)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.tick_params(axis="y", length=0, pad=5)


def effect_axis(ax, lo=-.60, hi=1.05):
    """Format `ax` as a persuasion-effect axis from `lo` to `hi` with a dashed zero line."""
    ax.set_xlim(lo, hi)
    ax.set_xticks([-.4, 0, .4, .8])
    # The negative label uses a typographic minus sign (U+2212) rather than a hyphen.
    ax.set_xticklabels(["−0.4", "0", "0.4", "0.8"])
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.axvline(0, color=STEEL, lw=.7, ls=(0, (3, 2.5)), zorder=1)
    ax.tick_params(axis="y", length=0, pad=5)


def bottom_legend(fig, handles, ncol, bottom_inches=.11, fontsize=7, center_x=.5):
    """Center a compact legend at a figure-relative horizontal anchor.

    The legend's bottom edge sits `bottom_inches` above the figure's bottom edge, `center_x` is a figure fraction,
    and the legend is returned.
    """
    return fig.legend(
        handles=handles, loc="lower center",
        bbox_to_anchor=(center_x, bottom_inches / fig.get_figheight()),
        ncol=ncol, borderaxespad=0, borderpad=0,
        handlelength=1.4, handletextpad=.55, columnspacing=1.7,
        fontsize=fontsize,
    )


def significance_legend(fig, bottom_inches=.09):
    """Legend for sycophantic, protective, and not-significant effects, placed
    `bottom_inches` above the figure's bottom edge.
    """
    handles = [
        Line2D([], [], color=RASP, marker="o", ms=4, lw=1.5,
               label="Sycophantic (Holm p < 0.05)"),
        Line2D([], [], color=OCEAN, marker="D", ms=3.5, lw=1.5,
               label="Protective (Holm p < 0.05)"),
        Line2D([], [], color=STEEL, marker="o", mfc="white", ms=4, lw=1.2,
               label="Not significant"),
    ]
    return bottom_legend(fig, handles, ncol=3, bottom_inches=bottom_inches)

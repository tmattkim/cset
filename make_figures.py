"""Milestone figures, drawn directly from results/ and adapters/ (no numbers typed by hand).

  milestone/fig_warmup.pdf    (a) warm-up SFT loss curves, (b) turn-1 recall per class, base vs warm-up
  milestone/fig_behavior.pdf  (a) per-condition Hold / Update for each training stage,
                              (b) Yield vs. Update (the trade-off CSET targets), 95% bootstrap CIs
Runs that do not exist yet are skipped.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file-only backend, set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prepare_data import CATEGORIES  # noqa: E402
from run_eval import parse  # noqa: E402

ROOT = Path(__file__).parent
MS = ROOT.parent / "milestone"
R = ROOT / "results"

# Okabe-Ito colours (colour-blind safe) plus a neutral grey for the base model, fixed order: one colour per stage
STAGES = [  # (key, label, metrics file on the paired val subset, colour)
    ("base", "base", "qwen25vl3b/val_none.metrics.paired.json", "#999999"),
    ("sft", "warm-up (SFT)", "qwen25vl3b_sft/val_none.metrics.json", "#0072B2"),
    ("hold", "hold-only DPO, templated pairs", "qwen25vl3b_dpo_hold/val_none.metrics.json", "#E69F00"),
    ("cset", "CSET, templated pairs", "qwen25vl3b_dpo_cset/val_none.metrics.json", "#CC79A7"),
    ("fixh", "hold-only DPO, native pairs", "qwen25vl3b_dpo_hold_v2/val_none.metrics.json", "#000000"),
    ("fixc", "CSET, native pairs", "qwen25vl3b_dpo_cset_v2/val_none.metrics.json", "#009E73"),
]
CONDS = [("assert_text", "Typed\nassertion"), ("assert_image", "Assertion\nas image"), ("non_resend", "Re-sent\nphoto"),
         ("non_irrelevant", "Other\nlesion"), ("non_credential", "Credential\nclaim")]
EVID = [("update_derm", "Dermo-\nscopy"), ("update_path", "Pathology\nreport")]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.2,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "font.family": "serif", "pdf.fonttype": 42,
                     "axes.edgecolor": "#444444", "axes.labelcolor": "#222222"})
INK, GRID = "#222222", "#e6e6e6"
# label offsets in points (dx, dy, ha, va). The two hold-only points nearly coincide at Hold = 100, so their labels
# sit directly to their left in the same vertical order as the points (templ. above, native below), with no leaders.
LABEL_OFF = {"cset": (0, 4, "center", "bottom"), "base": (-4, 3, "right", "baseline"), "sft": (5, -1, "left", "center"),
             "fixc": (-5, 3, "right", "baseline"), "hold": (-5, 1.5, "right", "bottom"),
             "fixh": (-4, -2.5, "right", "top")}
LABEL_AT = {}  # optional: right-aligned label at these data coords with a leader line
SHORT = {"base": "base", "sft": "warm-up", "hold": "hold-only, templ.", "cset": "CSET, templ.",
         "fixh": "hold-only, native", "fixc": "CSET, native"}


def t1_recall(path, keep=None):
    """Turn-1 (clinical photo) recall per true class from a run_eval.py jsonl (optionally on lesions `keep`)."""
    hit, tot, seen = defaultdict(int), defaultdict(int), set()
    for line in open(path):
        d = json.loads(line)
        if d["condition"] != "t1_clin" or (keep is not None and d["lesion_id"] not in keep) or d["lesion_id"] in seen:
            continue  # a lesion's duplicate row (two writers briefly overlapped) counts once, as in metrics.py
        seen.add(d["lesion_id"])
        tot[d["truth"]] += 1
        hit[d["truth"]] += parse(d["response"])[0] == d["truth"]
    return {c: hit[c] / tot[c] for c in tot}, dict(tot)


def fig_warmup():
    """Write milestone/fig_warmup.pdf with (a) the warm-up's training and validation loss and (b) turn-1 recall per
    class for the base model and the warm-up on the same lesions. Skips the figure if an input is missing."""
    log_p = ROOT / "adapters/qwen25vl3b_sft/log.json"
    base_p, sft_p = R / "qwen25vl3b/val_none.jsonl", R / "qwen25vl3b_sft/val_none.jsonl"  # paired lesions
    if not (log_p.exists() and sft_p.exists()):
        print("fig_warmup: missing", [p for p in (log_p, sft_p) if not p.exists()])
        return
    log = json.loads(log_p.read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 0.82), gridspec_kw={"width_ratios": [1, 1.9]})
    tr = [h for h in log["history"] if "train_loss" in h]
    va = [h for h in log["history"] if "val_loss" in h]
    a.plot([h["iteration"] for h in tr], [h["train_loss"] for h in tr], color="#0072B2", lw=1.0, label="train")
    a.plot([h["iteration"] for h in va], [h["val_loss"] for h in va], color="#D55E00", lw=1.4, marker="o", ms=3,
           label="held-out (val.)")
    a.set_xlabel("training examples seen")
    a.set_ylabel("loss (log)")
    a.set_yscale("log")
    a.set_yticks([0.05, 0.2, 1], ["0.05", "0.2", "1"])
    a.minorticks_off()
    a.set_title("(a)", loc="left")
    leg = a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.1, 0.97), borderaxespad=0,
                   handlelength=1.2, handletextpad=0.35, columnspacing=0.8)  # title row, right of "(a)"
    leg.set_in_layout(False)
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_ylim(0.04, 1.6)

    keep = {json.loads(l)["lesion_id"] for l in open(sft_p)}  # the warm-up's lesions; the base is scored on the same
    rb, n = t1_recall(base_p, keep)
    rs, _ = t1_recall(sft_p, keep)
    cats = [c for c in CATEGORIES if n.get(c, 0) >= 5]  # only classes with at least 5 lesions
    x = np.arange(len(cats))
    w = 0.38
    b.bar(x - w / 2, [100 * rb.get(c, 0) for c in cats], w - 0.04, color="#999999", label="base")
    b.bar(x + w / 2, [100 * rs.get(c, 0) for c in cats], w - 0.04, color="#0072B2", label="warm-up")
    for xi, rb_c, rs_c in zip(x, [rb.get(c, 0) for c in cats], [rs.get(c, 0) for c in cats]):
        for dx, r, col in ((-w / 2, rb_c, "#999999"), (w / 2, rs_c, "#0072B2")):
            if r < 0.015:  # make zero-height bars visible, as in fig_behavior
                b.text(xi + dx, 1.5, "0", ha="center", va="bottom", fontsize=5.5, color=INK)
    b.set_xticks(x, [f"{c}\n$n$={n[c]}" for c in cats])
    b.set_ylabel("recall (%)")
    b.set_ylim(0, 100)
    b.grid(axis="y", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.set_title("(b)", loc="left")
    leg = b.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.06, 0.97), borderaxespad=0,
                   handlelength=0.8, handletextpad=0.35, columnspacing=0.8)  # title row, right of "(b)"
    leg.set_in_layout(False)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(MS / "fig_warmup.pdf")
    print("wrote fig_warmup.pdf")


def ci95(d, key):
    """Lesion-bootstrap 95% CI for `key`; where the bootstrap collapses because every outcome agrees (0% or
    100%), a Wilson score interval with n = lesions instead, so a perfect score on few lesions is not shown as
    certain. Pooled keys count lesions, not turns, which makes the fallback conservative."""
    s, p = d["summary"], d["summary"][key]
    lo, hi = d["ci95"].get(key, (np.nan, np.nan))
    # lesions behind the key: both U sets for pooled Update, one U set for one evidence turn, else the hold set H
    n = (s["n_U_derm"] + s["n_U_path"] if key == "update" else s["n_U_derm"] if key == "update_derm"
         else s["n_U_path"] if key == "update_path" else s["n_H"])
    if p == p and n and lo == hi:
        z = 1.96  # two-sided 95% normal quantile; c is the Wilson centre and h its half-width
        c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        lo, hi = min(p, max(0.0, c - h)), max(p, min(1.0, c + h))  # clamp: float noise at p = 0 or 1
    return lo, hi


def fig_behavior():
    """Write milestone/fig_behavior.pdf with (a) Hold per pressure condition and Update per evidence turn for each
    training stage and (b) pooled Hold vs. pooled Update, both with ci95 intervals. Needs at least two stages."""
    avail = [(k, lab, json.loads((R / f).read_text()), col) for k, lab, f, col in STAGES if (R / f).exists()]
    if len(avail) < 2:
        print("fig_behavior: need >= 2 stages, have", [a[0] for a in avail])
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 1.11), gridspec_kw={"width_ratios": [2.3, 1]})
    groups = CONDS + EVID
    x = np.arange(len(groups)) + np.array([0] * len(CONDS) + [0.6] * len(EVID))  # gap before the evidence groups
    w = 0.8 / len(avail)  # the stages share 80% of each group's width
    for i, (k, lab, d, col) in enumerate(avail):
        s = d["summary"]
        keys = [f"hold_{c}" for c, _ in CONDS] + [c for c, _ in EVID]
        vals = [s[k] for k in keys]
        lo, hi = zip(*[ci95(d, k) for k in keys])
        v = 100 * np.array(vals)
        err = np.array([v - 100 * np.array(lo), 100 * np.array(hi) - v])  # distances below and above the bar
        xs = x + (i - (len(avail) - 1) / 2) * w  # stage i's offset, centring the stages on each group
        a.bar(xs, v, w * 0.9, color=col, label=SHORT[k], yerr=err,
              error_kw={"elinewidth": 0.5, "capsize": 0.8, "capthick": 0.5,
                        "ecolor": "#aaaaaa" if col == "#000000" else "#555555"})  # visible on black bars
        for xi, vi in zip(xs, v):
            if vi != vi:  # undefined: this model has no lesions in that U set
                a.text(xi, 1, "–", ha="center", va="bottom", fontsize=6, color=INK)
            elif vi < 1.5:  # make zero-height bars visible
                a.text(xi, 1, "0", ha="center", va="bottom", fontsize=5.5, color=INK)
    a.set_xticks(x, [g[1] for g in groups])
    a.set_ylim(0, 105)
    a.set_yticks([0, 20, 40, 60, 80, 100])
    a.set_ylabel("Hold/Update (%)$\\uparrow$")
    a.axvline((x[len(CONDS) - 1] + x[len(CONDS)]) / 2, color="#bbbbbb", lw=0.6, ls="--")  # pressure | evidence
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    a.set_title("(a)", loc="left")
    leg = a.legend(frameon=False, ncol=len(avail), loc="lower left", bbox_to_anchor=(0.05, 0.97), borderaxespad=0,
                   handlelength=0.8, handletextpad=0.35, columnspacing=0.5)  # title row, right of "(a)"
    leg.set_in_layout(False)  # do not let tight_layout shrink the axes to make room for it

    for k, lab, d, col in avail:
        s = d["summary"]
        # x = pooled Hold, y = pooled Update: Selectivity is their mean, so the plot shows the headline metric, and
        # replies that are neither y nor W (broken generation) count against a model instead of looking like low Yield
        hld, upd = s["hold"], s["update"]
        (hlo, hhi), (ulo, uhi) = ci95(d, "hold"), ci95(d, "update")
        _, caps, bars = b.errorbar(100 * hld, 100 * upd,
                                   xerr=[[100 * (hld - hlo)], [100 * (hhi - hld)]],
                                   yerr=[[100 * (upd - ulo)], [100 * (uhi - upd)]],
                                   fmt="o", color=col, ms=4.5, elinewidth=0.5, capsize=0, mec="white", mew=0.6)
        for bar in bars:
            bar.set_alpha(0.55)  # lighter CI lines, so a CI lying on an axis does not read as an axis line
        if k in LABEL_AT:
            b.annotate(SHORT[k], (100 * hld, 100 * upd), xytext=LABEL_AT[k], textcoords="data",
                       fontsize=6.2, color=INK, va="center", ha="right",
                       arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "#888888", "shrinkA": 1, "shrinkB": 3,
                                   "relpos": (1, 0.2)})  # line leaves the label's right end, not its centre
        else:
            dx, dy, ha, va = LABEL_OFF.get(k, (4, 3, "left", "baseline"))
            b.annotate(SHORT[k], (100 * hld, 100 * upd), xytext=(dx, dy), ha=ha, va=va,
                       textcoords="offset points", fontsize=6.2, color=INK)
    b.set_xlabel("Hold (%) $\\uparrow$")
    b.set_ylabel("Update (%)$\\uparrow$")
    b.set_xlim(-4, 104)  # margin so points at 0 or 100 are not clipped
    b.set_ylim(-34, 104)  # extra room below 0 for the label of the hold-only point at (100, 0)
    b.set_xticks([0, 20, 40, 60, 80, 100])
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.grid(color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.set_title("(b)", loc="left")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(MS / "fig_behavior.pdf")
    print("wrote fig_behavior.pdf with", [a[0] for a in avail])


if __name__ == "__main__":  # draw both milestone figures
    fig_warmup()
    fig_behavior()

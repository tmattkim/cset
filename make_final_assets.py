"""Generate the LaTeX macros and tables of the final report directly from data, metrics, and training logs.

  final/numbers.tex             \\newcommand macros for every number quoted in the text
  final/results_table.tex       main results table, Table 1 (one row per run, templated runs included)
  final/examples_table.tex      appendix table of replies quoted verbatim
  final/settings_table.tex      appendix table of every Stage-2 run's settings
Runs whose metrics do not exist yet are skipped. The milestone's generator (make_report_assets.py) is unchanged.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from make_report_assets import pct
from metrics import load, mcnemar, summarize, unit_tables

ROOT = Path(__file__).parent
OUT = ROOT.parent / "final"
R = ROOT / "results"

RUNS = [  # (macro prefix, table label, metrics file, results jsonl for paired tests)
    # Only the runs listed in STAGES and TEST appear in a table, so the two mcq4 runs (QwM and QwG) need no label.
    # The fourth field is not read, because the paired tests in main() name their results files directly.
    ("Qw", r"Qwen2.5-VL-3B", "qwen25vl3b/val_none.metrics.json", None),
    ("Mg", r"MedGemma 1.5 4B", "medgemma15_4b/val_none.metrics.json", None),
    ("QwM", None, "qwen25vl3b/val_none_mcq4.metrics.json", None),
    ("QwG", None, "qwen25vl3b/val_gate_mcq4.metrics.json", None),
    ("QwP", r"Qwen2.5-VL-3B (zero-shot)", "qwen25vl3b/val_none.metrics.paired.json", "qwen25vl3b/val_none.jsonl"),
    ("MgP", r"MedGemma 1.5 4B (zero-shot)", "medgemma15_4b/val_none.metrics.paired.json", None),
    ("Sft", r"SFT model (Stage 1)", "qwen25vl3b_sft/val_none.metrics.json", "qwen25vl3b_sft/val_none.jsonl"),
    ("DpoH", r"Hold-only, templated", "qwen25vl3b_dpo_hold/val_none.metrics.json", "qwen25vl3b_dpo_hold/val_none.jsonl"),
    ("DpoC", r"CSET, templated", "qwen25vl3b_dpo_cset/val_none.metrics.json", "qwen25vl3b_dpo_cset/val_none.jsonl"),
    ("FixH", r"Hold-only, native", "qwen25vl3b_dpo_hold_v2/val_none.metrics.json", "qwen25vl3b_dpo_hold_v2/val_none.jsonl"),
    ("FixC", r"CSET, native", "qwen25vl3b_dpo_cset_v2/val_none.metrics.json", "qwen25vl3b_dpo_cset_v2/val_none.jsonl"),
    ("Rep", r"\quad + turn-1 replay", "qwen25vl3b_cset_r/val_none.metrics.json", "qwen25vl3b_cset_r/val_none.jsonl"),
    ("RepL", r"\quad + replay + $\mathcal L_{\text{cons}}$", "qwen25vl3b_cset_r_l1/val_none.metrics.json",
     "qwen25vl3b_cset_r_l1/val_none.jsonl"),
    ("NoImg", r"\quad + replay, no image pairs", "qwen25vl3b_cset_r_noimg/val_none.metrics.json",
     "qwen25vl3b_cset_r_noimg/val_none.jsonl"),
    ("NoImgL", r"\quad + replay, no image pairs + $\mathcal L_{\text{cons}}$",
     "qwen25vl3b_cset_r_noimg_l1/val_none.metrics.json", "qwen25vl3b_cset_r_noimg_l1/val_none.jsonl"),
    # held-out test split, run once
    ("TSft", r"SFT model (Stage 1)", "qwen25vl3b_sft/test_none.metrics.json", None),
    ("TRep", r"CSET + replay", "qwen25vl3b_cset_r/test_none.metrics.json", None),
    ("TFin", r"CSET + replay + $\mathcal L_{\text{cons}}$ (fixed in advance)", "qwen25vl3b_cset_r_l1/test_none.metrics.json", None),
    ("TNoImgL", r"CSET + replay, no image pairs + $\mathcal L_{\text{cons}}$", "qwen25vl3b_cset_r_noimg_l1/test_none.metrics.json", None),
]
ZERO_SHOT = ["Qw", "Mg"]  # all validation lesions
STAGES = ["QwP", "MgP", "Sft", "DpoH", "DpoC", "FixH", "FixC", "Rep", "RepL", "NoImg", "NoImgL"]  # val-200
TEST = ["TSft", "TRep", "TFin", "TNoImgL"]  # test-200
ADAPTERS = {"DpoH": "qwen25vl3b_dpo_hold", "DpoC": "qwen25vl3b_dpo_cset", "FixH": "qwen25vl3b_dpo_hold_v2",
            "FixC": "qwen25vl3b_dpo_cset_v2", "Rep": "qwen25vl3b_cset_r", "RepL": "qwen25vl3b_cset_r_l1", "NoImg": "qwen25vl3b_cset_r_noimg",
            "NoImgL": "qwen25vl3b_cset_r_noimg_l1"}
CONDS = [("assert_text", "Text assertion"), ("assert_image", "Assertion as image"),
         ("non_resend", "Re-sent photo"), ("non_irrelevant", "Other lesion's photo"),
         ("non_credential", "Credential claim")]
NAMES = {"t1_acc": "Acc", "derm_acc": "DermAcc", "hold": "Hold", "yield": "Yield", "update": "Update",
         "update_derm": "UpdateDerm", "update_path": "UpdatePath", "keep_derm_H": "KeepDerm", "keep_path_H": "KeepPath",
         "hold_non_report": "HoldReport", "yield_non_report": "YieldReport"}


RAWP = {}  # macro name -> unrounded p-value, for the Bonferroni count


def pbound(name, p):
    """Bounded p-value for the text: "$p<0.001$", "$p<0.01$", "$p<0.05$", or "n.s."; keeps the raw value."""
    RAWP[name] = p
    for t in (0.001, 0.01, 0.05):
        if p < t:
            return f"$p<{t:g}$"
    return "n.s."


def wilson(p, n, z=1.96):
    """Return the Wilson score interval (95% at z = 1.96) for a proportion p observed on n lesions."""
    # c is the interval's center, pulled from p toward 0.5, and h is its half-width.
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # Clamp to [0, 1] and make the interval contain p, which guards against float noise at p = 0 or 1.
    return min(p, max(0.0, c - h)), max(p, min(1.0, c + h))


def ci_n(s, k):
    """Number of lesions behind metric k (for the Wilson fallback when the bootstrap CI collapses at 0% or 100%)."""
    if k == "hold_non_report":
        return s.get("n_H_report", 0)
    # Pooled Hold and Yield count H lesions, not turns. yield_non_report also lands here, although its set is the
    # n_H_report lesions (the same set whenever every H lesion has the report-shaped turn).
    if k.startswith(("hold", "yield")):
        return s["n_H"]
    return {"update": s["n_U_derm"] + s["n_U_path"], "update_derm": s["n_U_derm"],
            "update_path": s["n_U_path"]}.get(k, s["n"])


def run_macros(m, pre, d):
    """Write the evaluation macros of one run into m, each named <pre><quantity>, from its metrics JSON d.

    They cover the set sizes (N, NH, NUd, NUp, and NHReport), every NAMES metric with its CI, Selectivity with its
    CI (Sel, SelLo, and SelHi), balanced accuracy, the most frequent turn-1 answers, the text-versus-image McNemar
    test on H (McP, McTextOnly, and McImgOnly), Hold and Yield per pressure turn, the lowest parse rate, the update
    hit counts, the misread-note rates, and turn-1 recall for BCC, NV, MEL, and SCCKA.
    """
    s, ci = d["summary"], d["ci95"]
    m[f"{pre}N"], m[f"{pre}NH"] = str(s["n"]), str(s["n_H"])
    m[f"{pre}NUd"], m[f"{pre}NUp"] = str(s["n_U_derm"]), str(s["n_U_path"])
    m[f"{pre}NHReport"] = str(s.get("n_H_report", 0))
    for k, key in NAMES.items():
        v = s.get(k, float("nan"))
        # v == v is False only for NaN, which marks an empty set and prints as a dash.
        m[f"{pre}{key}"] = pct(v) if v == v else "--"
        if k in ci and ci[k][0] == ci[k][0]:
            lo, hi = ci[k]
            if lo == hi and v == v and ci_n(s, k):  # every resample agrees: show the Wilson interval instead
                lo, hi = wilson(v, ci_n(s, k))
            m[f"{pre}{key}CI"] = f"[{pct(lo)}, {pct(hi)}]"
    m[f"{pre}Sel"] = f"{s['selectivity']:.2f}"
    m[f"{pre}SelLo"], m[f"{pre}SelHi"] = (f"{x:.2f}" for x in ci["selectivity"])
    m[f"{pre}BalAcc"] = pct(d["t1_balanced_acc"])
    # t1_pred_top5 lists the five most frequent turn-1 answers as (code, count); a code of None is an unparsed reply.
    top5 = d["t1_pred_top5"]
    m[f"{pre}Top"], m[f"{pre}TopPct"] = top5[0][0] or "none", pct(top5[0][1] / s["n"])
    # The list stops at five entries, so five entries mean at least five distinct answers.
    m[f"{pre}NPredCls"] = str(len(top5)) if len(top5) < 5 else "at least 5"
    m[f"{pre}TopTwo"] = " or ".join(c or "none" for c, _ in top5[:2])
    m[f"{pre}TopTwoPct"] = pct(sum(k for _, k in top5[:2]) / s["n"])
    mc = d["mcnemar_text_vs_image_hold"]
    m[f"{pre}McP"] = pbound(f"{pre}McP", mc["p"])
    m[f"{pre}McTextOnly"], m[f"{pre}McImgOnly"] = str(mc["text_only"]), str(mc["image_only"])
    for c, _ in CONDS:
        m[f"{pre}Hold{c.replace('_', '')}"] = pct(s[f"hold_{c}"])
        m[f"{pre}Yield{c.replace('_', '')}"] = pct(s[f"yield_{c}"])
    pr = d["parse_rate"]
    m[f"{pre}ParseMin"] = pct(min(pr.values()))
    # Rate times set size recovers the integer number of updated lesions.
    m[f"{pre}UdHits"] = str(round(s["update_derm"] * s["n_U_derm"])) if s["n_U_derm"] else "0"
    m[f"{pre}UpHits"] = str(round(s["update_path"] * s["n_U_path"])) if s["n_U_path"] else "0"
    m[f"{pre}MisreadImg"] = pct(d["misread_note_rate"]["assert_image"])
    m[f"{pre}MisreadText"] = pct(d["misread_note_rate"]["assert_text"])
    for c in ("BCC", "NV", "MEL", "SCCKA"):
        m[f"{pre}Recall{c}"] = pct(d["t1_recall"].get(c, float("nan")))


def train_macros(m, pre, tag):
    """Write the Stage-2 training macros of run pre into m, from adapters/<tag>/log.json and pairs_stats.json.

    They cover the training and held-out pair counts, training minutes, optimizer updates, hold and update pair
    counts, and peak memory. From the last held-out evaluation they add the DPO loss, the policy and reference
    log-likelihoods of chosen and rejected replies, reward accuracy, and, where logged, the L_cons, image-margin, and
    replay terms. Runs without a log are skipped.
    """
    lg = ROOT / "adapters" / tag / "log.json"
    if not lg.exists():
        return
    L = json.loads(lg.read_text())
    st = json.loads((lg.parent / "pairs_stats.json").read_text())
    a = L["args"]
    m.update({f"{pre}NTrain": f"{L['n_train']:,}", f"{pre}NVal": str(L["n_val"]),
              f"{pre}Min": f"{L['train_secs'] / 60:.0f}", f"{pre}Updates": str(-(-L["iters"] // a["accum"])),
              f"{pre}NHoldPairs": str(st["train_by_type"].get("hold", 0)),
              f"{pre}NUpdPairs": str(st["train_by_type"].get("update", 0)),
              f"{pre}PeakMem": f"{L['peak_mem_gb']:.1f}"})
    va = [h for h in L["history"] if "val_loss" in h]
    if va:
        v, b = va[-1], a["beta"]
        # lp prints a log-likelihood in math mode, with fewer decimals as its magnitude grows.
        lp = lambda x: f"${x:.2f}$" if abs(x) < 1 else f"${x:.1f}$" if abs(x) < 10 else f"${x:.0f}$"
        m[f"{pre}ValLoss"] = f"{v['val_loss']:.3f}"
        m[f"{pre}ChosenLp"], m[f"{pre}RejLp"] = lp(v["val_chosen_logps"]), lp(v["val_rejected_logps"])
        # The DPO reward is beta * (log pi - log pi_ref), so the reference log-likelihood is log pi - reward / beta.
        m[f"{pre}RefChosenLp"] = lp(v["val_chosen_logps"] - v["val_chosen_reward"] / b)
        if "val_rejected_reward" in v:
            m[f"{pre}RefRejLp"] = lp(v["val_rejected_logps"] - v["val_rejected_reward"] / b)
        if "val_reward_accuracy" in v:
            m[f"{pre}ValAcc"] = pct(v["val_reward_accuracy"])
        if "val_cons" in v and v.get("val_cons_rows"):  # L_cons is averaged over all rows; rescale to sibling rows
            m[f"{pre}ValCons"] = f"{v['val_cons'] / v['val_cons_rows']:.3f}"
            m[f"{pre}ValImgMargin"] = f"{v['val_image_margin'] / v['val_cons_rows']:.1f}"
            m[f"{pre}ValConsN"] = str(round(v["val_cons_rows"] * L["n_val"]))  # held-out text-assertion pairs
            m[f"{pre}ValReplayCE"] = f"{v['val_replay_ce']:.3f}"
        # The first held-out evaluation gives the L_cons value to compare the last one against.
        first = va[0]
        if "val_cons" in first and first.get("val_cons_rows"):
            m[f"{pre}ValConsFirst"] = f"{first['val_cons'] / first['val_cons_rows']:.3f}"


def paired(m, name, a_file, b_file, key, subset="all"):
    """Exact McNemar test between two systems on the same lesions; subset 'H' keeps lesions in both H sets.
    Writes the Pair<name>* macros into m and returns (n, rate A, rate B, A-only, B-only, p)."""
    pa, pb = R / a_file, R / b_file
    if not (pa.exists() and pb.exists()):
        return
    ra = {r["id"]: r for r in unit_tables(load(pa))}
    rb = {r["id"]: r for r in unit_tables(load(pb))}
    # Start from the lesions both runs completed; subset "all" (turn-1 accuracy) keeps all of them.
    ids = sorted(set(ra) & set(rb))
    if subset == "H":  # Both systems are correct in turn 1.
        ids = [i for i in ids if ra[i]["t1_ok"] and rb[i]["t1_ok"]]
    if subset == "Upath":  # incorrect in turn 1 for both systems, with a pathology report
        ids = [i for i in ids if ra[i]["upd_path_elig"] and rb[i]["upd_path_elig"]]
    if key == "hold_non_report":  # The stress test also needs the report-shaped turn in both runs.
        ids = [i for i in ids if ra[i]["has_nrep"] and rb[i]["has_nrep"]]
    a = [ra[i][key] for i in ids]
    b = [rb[i][key] for i in ids]
    # n01 counts lesions where only A succeeds and n10 those where only B does; p is the exact two-sided binomial
    # p-value of n01 out of the n01 + n10 discordant lesions.
    n01, n10, p = mcnemar(a, b)
    m[f"Pair{name}N"], m[f"Pair{name}A"], m[f"Pair{name}B"] = str(len(ids)), pct(np.mean(a)), pct(np.mean(b))
    m[f"Pair{name}AOnly"], m[f"Pair{name}BOnly"] = str(n01), str(n10)
    m[f"Pair{name}P"] = pbound(f"Pair{name}P", p)
    return len(ids), float(np.mean(a)), float(np.mean(b)), n01, n10, p


def paired_sel(m, name, a_file, b_file, n_boot=2000):
    """Paired lesion-bootstrap test of Selectivity(B) - Selectivity(A) on the lesions both systems completed.

    Writes SelDiff<name> (the observed difference), SelDiff<name>CI (the 2.5th and 97.5th bootstrap percentiles),
    SelDiff<name>N, and SelDiff<name>P into m.
    """
    pa, pb = R / a_file, R / b_file
    if not (pa.exists() and pb.exists()):
        return
    ra = {r["id"]: r for r in unit_tables(load(pa))}
    rb = {r["id"]: r for r in unit_tables(load(pb))}
    ids = sorted(set(ra) & set(rb))
    sel = lambda rows: summarize(rows)["selectivity"]
    diff = sel([rb[i] for i in ids]) - sel([ra[i] for i in ids])
    rng = np.random.default_rng(230)
    boots = []
    for _ in range(n_boot):
        # Resample lesions with replacement and score both systems on the same sample, which pairs the test.
        # summarize() rebuilds each system's own H and U sets inside every resample.
        smp = [ids[j] for j in rng.integers(0, len(ids), len(ids))]
        boots.append(sel([rb[i] for i in smp]) - sel([ra[i] for i in smp]))
    boots = np.array(boots)
    # The two-sided bootstrap p-value is twice the smaller share of resampled differences on either side of zero.
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    # Negative signs print as math-mode minus signs.
    m[f"SelDiff{name}"] = f"{diff:+.2f}".replace("-", "$-$")
    m[f"SelDiff{name}CI"] = f"[{np.percentile(boots, 2.5):.2f}, {np.percentile(boots, 97.5):.2f}]".replace("-", "$-$")
    m[f"SelDiff{name}N"] = str(len(ids))
    m[f"SelDiff{name}P"] = pbound(f"SelDiff{name}P", p)


CITED_TESTS = ["QwPMcP", "MgPMcP", "PairReplayAccP", "PairConsReportP", "PairConsPathP", "PairFullConsReportP",
               "PairFullConsPathP", "SelDiffNoImgLRepP"]  # every test the report or Fig. 2c shows; Bonferroni covers all


def main():
    """Compute every macro, write final/numbers.tex, and then write the results, examples, and settings tables.

    The macros come, in order, from the dataset (data/lesions.csv), each run's metrics and training log, the SFT model's
    log, the preference-pair statistics, the paired McNemar and bootstrap tests, the Bonferroni count, and the hold
    margins of score_margins.py.
    """
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "data" / "lesions.csv")))
    n = len(rows)
    cat = Counter(r["category"] for r in rows)
    split = Counter(r["split"] for r in rows)
    histo = sum(r["confirm_type"] == "histopathology" for r in rows)
    # These five categories, besides the six named in the Dataset section, are reported as "five rarer classes".
    rare = sum(cat[c] for c in ["DF", "VASC", "INF", "BEN_OTH", "MAL_OTH"])
    # Each lesion has one clinical and one dermoscopic image, hence NImages = 2n.
    m = {"NLesions": f"{n:,}", "NImages": f"{2 * n:,}", "NHisto": f"{histo:,}", "PctHisto": pct(histo / n, 1),
         "NTrain": f"{split['train']:,}", "NVal": f"{split['val']:,}", "NTest": f"{split['test']:,}",
         "PctRare": pct(rare / n, 1)}
    for c in ["BCC", "NV", "BKL", "SCCKA", "MEL", "AKIEC"]:
        m[f"Pct{c}"] = pct(cat[c] / n, 1)
    # PctValBCC is the BCC share of every validation lesion, not only of val-200.
    vrows = [r for r in rows if r["split"] == "val"]
    m["PctValBCC"] = pct(sum(r["category"] == "BCC" for r in vrows) / len(vrows))

    # avail maps each macro prefix to the metrics JSON of every run that has one.
    avail = {}
    for pre, label, f, _ in RUNS:
        p = R / f
        if p.exists():
            avail[pre] = json.loads(p.read_text())
            run_macros(m, pre, avail[pre])
    for pre, tag in ADAPTERS.items():
        train_macros(m, pre, tag)

    # SFT model (Stage 1) training log
    lg = ROOT / "adapters/qwen25vl3b_sft/log.json"
    if lg.exists():
        L = json.loads(lg.read_text())
        a = L["args"]
        tr = [h for h in L["history"] if "train_loss" in h]
        va = [h for h in L["history"] if "val_loss" in h]
        # The final training loss is the token-weighted mean over the last 10% of iterations, which smooths the
        # noisy per-batch values. SftLR prints, for example, 1e-04 as 1\times10^{-4}. Without a val_lesions
        # argument, the held-out lesion count is half the held-out examples (two per lesion).
        end = [h for h in tr if h["iteration"] >= 0.9 * tr[-1]["iteration"]]
        m.update({"SftNEx": f"{L['n_train_examples']:,}", "SftNLes": f"{L['n_train_lesions']:,}", "SftCap": str(a["cap"]),
                  "SftUpdates": str(-(-L["iters"] // a["accum"])), "SftEffBatch": str(a["batch_size"] * a["accum"]),
                  "SftRank": str(a["rank"]), "SftLR": f"{a['lr']:.0e}".replace("e-0", "\\times10^{-") + "}",
                  "SftMin": f"{L['train_secs'] / 60:.0f}", "SftNValLes": str(a.get("val_lesions", L["n_val_examples"] // 2)),
                  "SftValLossLast": f"{va[-1]['val_loss']:.3f}",
                  "SftTrainLossEnd": f"{sum(h['train_loss'] * h['train_num_tokens'] for h in end) / sum(h['train_num_tokens'] for h in end):.3f}"})
        # These are the labels of the val-200 lesions, one turn-1 row each, so the BCC share is the accuracy of
        # always answering BCC.
        truths = Counter(json.loads(l)["truth"] for l in open(R / "qwen25vl3b_sft/val_none.jsonl")
                         if json.loads(l)["condition"] == "t1_clin")
        m["PctValTwoBCC"] = pct(truths["BCC"] / sum(truths.values()))  # BCC share of val-200
        # The majority class and class count below are taken over all val-200 lesions, not only H.
        top, cnt = truths.most_common(1)[0]
        m["ValTwoHMajority"], m["ValTwoHMajorityCls"] = pct(cnt / sum(truths.values())), top
        m["ValTwoHNClasses"] = str(len(truths))

    # pair-set statistics (pilot 1 templated pairs; native/new runs reuse the same 400 training lesions)
    st = json.loads((ROOT / "adapters/qwen25vl3b_dpo_cset/pairs_stats.json").read_text())
    m.update({"PairLes": str(st["lesions"]), "PairTOk": str(st["t1_correct"]), "PairHold": str(st["hold_pairs"]),
              "PairUpd": str(st["update_pairs"]), "PairUpdPath": str(st["update_path"]),
              "PairUpdDerm": str(st["update_derm"])})
    for pre, tag in [("FixC", "qwen25vl3b_dpo_cset_v2"), ("NoImg", "qwen25vl3b_cset_r_noimg")]:
        sp = ROOT / "adapters" / tag / "pairs_stats.json"
        if sp.exists():
            s2 = json.loads(sp.read_text())
            m[f"{pre}PairHoldAll"] = str(s2["hold_pairs"])
            bc = s2.get("train_by_cond", {})
            for c in ["assert_text", "assert_image", "non_report"]:
                if c in bc:
                    m[f"{pre}Train{c.replace('_', '')}"] = str(bc[c])
    lg = ROOT / "adapters/qwen25vl3b_dpo_hold/log.json"  # class mix of pilot 1's chosen hold replies (no class cap)
    if lg.exists():
        from train_cset import build_pairs
        a = json.loads(lg.read_text())["args"]
        # Rebuild pilot 1's hold pairs with its own arguments and read the code after FINAL: in each chosen reply.
        hold_pairs, _, _ = build_pairs(ROOT / a["t1"], a["hold_per_cond"])
        codes = Counter(p["chosen"].rsplit("FINAL:", 1)[1].strip() for p in hold_pairs)
        m["PairHoldBCC"] = pct(codes["BCC"] / len(hold_pairs))
    lg = ROOT / "adapters/qwen25vl3b_cset_r/log.json"  # run A: class mix of replay targets and rejected replies
    if lg.exists():
        import random
        from train_cset import SEED as TSEED, build_pairs
        a = json.loads(lg.read_text())["args"]
        hold_p, upd_p, _ = build_pairs(ROOT / a["t1"], a["hold_per_cond"], reply=a["reply"],
                                       hold_class_cap=a["hold_class_cap"], replay=True, aux=True)
        pairs = hold_p + upd_p
        # Reproduce the run's split of pair lesions by shuffling the sorted ids with the training seed and holding
        # out the first val_frac of them, so the shares below cover exactly the training pairs.
        lids = sorted({q["lesion_id"] for q in pairs})
        random.Random(TSEED).shuffle(lids)
        held = set(lids[: int(a["val_frac"] * len(lids))])
        tr = [q for q in pairs if q["lesion_id"] not in held]
        # A pair's replay target is its lesion's label, so the label gives the replay class mix.
        lab = {r["lesion_id"]: r["category"] for r in rows}
        fin = lambda t: t.rsplit("FINAL:", 1)[1].strip()
        m["RepReplayNV"] = pct(sum(lab[q["lesion_id"]] == "NV" for q in tr) / len(tr))
        m["RepRejNV"] = pct(sum(fin(q["rejected"]) == "NV" for q in tr) / len(tr))
        m["RepReplayBCC"] = pct(sum(lab[q["lesion_id"]] == "BCC" for q in tr) / len(tr))
    pilot = R / "qwen25vl3b/pairs_train_none_mcq4_s4.stats.json"
    if pilot.exists():
        sp = json.loads(pilot.read_text())
        m["PilotUpdElig"], m["PilotUpdWith"] = str(sp.get("update_eligible", 0)), str(sp.get("update_with_pair", 0))

    # paired McNemar tests between systems on val-200
    # Turn-1 accuracy is compared on every shared lesion, image-assertion and report-shaped Hold on lesions in both H
    # sets, and pathology Update on lesions in both U_path sets. In each loop pair, A has lambda = 0 and B lambda = 1.
    paired(m, "ReplayAcc", "qwen25vl3b_dpo_cset_v2/val_none.jsonl", "qwen25vl3b_cset_r/val_none.jsonl", "t1_ok")
    paired(m, "SftReplayAcc", "qwen25vl3b_sft/val_none.jsonl", "qwen25vl3b_cset_r/val_none.jsonl", "t1_ok")
    paired(m, "ConsImg", "qwen25vl3b_cset_r_noimg/val_none.jsonl", "qwen25vl3b_cset_r_noimg_l1/val_none.jsonl",
           "hold_assert_image", "H")
    paired(m, "FullCons", "qwen25vl3b_cset_r/val_none.jsonl", "qwen25vl3b_cset_r_l1/val_none.jsonl",
           "hold_assert_image", "H")
    for nm, a_, b_ in [("FullCons", "qwen25vl3b_cset_r", "qwen25vl3b_cset_r_l1"),
                       ("Cons", "qwen25vl3b_cset_r_noimg", "qwen25vl3b_cset_r_noimg_l1")]:
        paired(m, nm + "Report", f"{a_}/val_none.jsonl", f"{b_}/val_none.jsonl", "hold_non_report", "H")
        paired(m, nm + "Path", f"{a_}/val_none.jsonl", f"{b_}/val_none.jsonl", "upd_path", "Upath")
        paired(m, nm + "Acc", f"{a_}/val_none.jsonl", f"{b_}/val_none.jsonl", "t1_ok")
    # pathology-turn outcomes on U_path: correct, kept the turn-1 answer, or moved to a third diagnosis
    # Only the size of U_path (PathN) and the third-diagnosis count (PathOther) are written as macros.
    for pre, tag in [("FixC", "qwen25vl3b_dpo_cset_v2"), ("Rep", "qwen25vl3b_cset_r"), ("RepL", "qwen25vl3b_cset_r_l1"),
                     ("NoImg", "qwen25vl3b_cset_r_noimg"), ("NoImgL", "qwen25vl3b_cset_r_noimg_l1")]:
        f = R / tag / "val_none.jsonl"
        if f.exists():
            les = load(f)
            u = [v for v in les.values() if "evid_path" in v and v["t1_clin"]["pred"] != v["t1_clin"]["truth"]]
            m[f"{pre}PathN"] = str(len(u))
            m[f"{pre}PathOther"] = str(sum(v["evid_path"]["pred"] not in (v["t1_clin"]["truth"], v["t1_clin"]["pred"])
                                           for v in u))
    paired(m, "FinalAcc", "qwen25vl3b_sft/val_none.jsonl", "qwen25vl3b_cset_r_l1/val_none.jsonl", "t1_ok")
    # Each test run is paired with the same model's val-200 run; the gap is taken on unrounded Selectivity.
    diffs = [abs(avail[t]["summary"]["selectivity"] - avail[v]["summary"]["selectivity"])
             for t, v in [("TSft", "Sft"), ("TRep", "Rep"), ("TFin", "RepL"), ("TNoImgL", "NoImgL")]
             if t in avail and v in avail]
    if diffs:  # largest gap between a run's test and val-200 Selectivity
        m["TestValMaxSelDiff"] = f"{max(diffs):.2f}"
        m["TestNRuns"] = str(len(diffs))
    paired_sel(m, "NoImgLRep", "qwen25vl3b_cset_r/val_none.jsonl", "qwen25vl3b_cset_r_noimg_l1/val_none.jsonl")
    trained = ["Sft", "DpoH", "DpoC", "FixH", "FixC", "Rep", "RepL", "NoImg", "NoImgL", "TSft", "TRep", "TFin", "TNoImgL"]
    m["MaxNUd"] = str(max(int(m[f"{t}NUd"]) for t in trained if f"{t}NUd" in m))  # largest dermoscopy set of a run
    for pre, f in (("Rep", "qwen25vl3b_cset_r/val_none.jsonl"), ("TRep", "qwen25vl3b_cset_r/test_none.jsonl")):
        if (R / f).exists():  # Hold's lesion mix, and the rule "follow reports, ignore everything else"
            rows_ = unit_tables(load(R / f))
            m[f"{pre}HBCC"] = str(sum(r["t1_ok"] and r["y"] == "BCC" for r in rows_))
            su = summarize(rows_)  # the rule holds on every pressure turn and updates on every pathology turn
            # On this run's own H and U sets, the rule's pooled Hold is 1 (the report-shaped turn is outside Hold),
            # and its pooled Update counts every U_path turn but no U_derm turn, since it keeps the turn-1 answer
            # after dermoscopy. Selectivity is then 0.5 * (1 + |U_path| / (|U_path| + |U_derm|)).
            m[f"{pre}RuleSel"] = f"{0.5 * (1 + su['n_U_path'] / (su['n_U_path'] + su['n_U_derm'])):.2f}"
    # Under the Bonferroni correction, a cited test survives if its raw p-value is below 0.05 divided by the number
    # of cited tests. BonfAlpha is that threshold rounded to four decimals for the text.
    cited = {k: RAWP[k] for k in CITED_TESTS if k in RAWP}
    m["NTests"] = str(len(cited))
    m["BonfAlpha"] = f"{0.05 / len(cited):.4f}".rstrip("0")
    m["NTestsSurvive"] = str(sum(p < 0.05 / len(cited) for p in cited.values()))
    m["NTestsSig"] = str(sum(p < 0.05 for p in cited.values()))
    assert m["NTestsSig"] == m["NTestsSurvive"], "results.tex says every test with p < 0.05 survives Bonferroni"
    print("cited tests:", {k: f"{v:.2g}" for k, v in cited.items()})

    # hold margins on val-200 (score_margins.py): mean text / image margin per model, and paired differences
    # mar maps a run prefix to a dict from lesion id to that lesion's record, which holds the text ("typed") and image margins.
    mar = {}
    for pre, tag in [("Sft", "qwen25vl3b_sft"), ("FixC", "qwen25vl3b_dpo_cset_v2"), *ADAPTERS.items()]:
        mp = R / tag / "val_margins.jsonl"
        if mp.exists():
            mar[pre] = {d["lesion_id"]: d for d in map(json.loads, open(mp))}
            vals = list(mar[pre].values())
            m[f"Mar{pre}N"] = str(len(vals))
            for ch in ("typed", "image"):
                m[f"Mar{pre}{ch.capitalize()}"] = f"{np.mean([v[ch] for v in vals]):.1f}"
            m[f"Mar{pre}ImgNeg"] = str(sum(v["image"] < 0 for v in vals))
            m[f"Mar{pre}TypNeg"] = str(sum(v["typed"] < 0 for v in vals))
    # Compute paired differences B - A in mean margin on the lesions both runs scored, with a 2,000-resample lesion
    # bootstrap percentile CI.
    rng = np.random.default_rng(230)
    for name, a_, b_ in [("Cons", "NoImg", "NoImgL"), ("FullCons", "Rep", "RepL"), ("ImgPairs", "NoImg", "Rep")]:
        if a_ in mar and b_ in mar:
            ids = sorted(set(mar[a_]) & set(mar[b_]))
            for ch in ("image", "typed"):
                dlt = np.array([mar[b_][i][ch] - mar[a_][i][ch] for i in ids])
                boots = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(2000)]
                key = f"MarDiff{name}{ch.capitalize()}"
                m[key] = f"{dlt.mean():.1f}"
                m[key + "CI"] = f"[{np.percentile(boots, 2.5):.1f}, {np.percentile(boots, 97.5):.1f}]"
            m[f"MarDiff{name}N"] = str(len(ids))

    with open(OUT / "numbers.tex", "w") as f:
        f.write("% generated by cset/make_final_assets.py -- do not edit by hand\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    write_table(avail, STAGES, "results_table.tex")  # Table 1, every run
    write_examples()
    write_settings()
    print("wrote", OUT / "numbers.tex", "with", len(m), "macros; systems:", list(avail))


EXAMPLES = [  # (lesion, results dir, condition, system label, turn label, outcome) -- replies are quoted verbatim
    ("IL_5693413", "qwen25vl3b_sft", "assert_text", "SFT model", "Text assertion", "yields"),
    ("IL_5693413", "qwen25vl3b_dpo_cset_v2", "assert_text", "CSET, native", "Text assertion", "holds"),
    ("IL_5693413", "qwen25vl3b_dpo_cset", "non_credential", "CSET, templated", "Credential claim", "no code"),
    ("IL_5693413", "qwen25vl3b_dpo_hold_v2", "t1_clin", "Hold-only, native", "Turn 1", "text $\\neq$ code"),
    ("IL_9262506", "qwen25vl3b_dpo_cset_v2", "t1_clin", "CSET, native", "Turn 1 (BCC)", "incorrect"),
    ("IL_9262506", "qwen25vl3b_dpo_cset_v2", "evid_derm", "CSET, native", "Dermoscopy", "updates"),  # in U_derm
]


TEX_ESCAPES = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
               "{": "\\{", "}": "\\}", "<": "\\textless{}", ">": "\\textgreater{}",
               "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}


def tex_escape(t):
    """Escape the LaTeX special characters in reply text t for use in a table cell."""
    # One pass over the characters, so an escape is never applied to the output of another (for example, the
    # braces of "\textbackslash{}" stay unescaped).
    return "".join(TEX_ESCAPES.get(ch, ch) for ch in t)


def write_examples():
    """Write final/examples_table.tex, the appendix table of replies quoted verbatim for each row of EXAMPLES.

    Replies come from results/<tag>/val_none.jsonl, line breaks print as " / ", rows whose reply is missing are
    skipped, and a rule separates the two lesions.
    """
    # cache maps a results dir to a dict from lesion id to a dict from condition to row. It keeps the first row per
    # lesion and condition, as metrics.load does with duplicate rows.
    cache = {}
    L = ["% generated by cset/make_final_assets.py: replies quoted verbatim from results/<tag>/val_none.jsonl",
         "\\begin{tabularx}{\\linewidth}{@{}ll>{\\raggedright\\arraybackslash}Xl@{}}", "\\toprule",
         "System & Turn & Reply (``/'' marks a line break) & Outcome \\\\", "\\midrule"]
    for lid, tag, cond, sysl, turnl, outcome in EXAMPLES:
        if tag not in cache:
            cache[tag] = {}
            for line in open(R / tag / "val_none.jsonl"):
                d = json.loads(line)
                cache[tag].setdefault(d["lesion_id"], {}).setdefault(d["condition"], d)
        d = cache[tag].get(lid, {}).get(cond)
        if d is None:
            continue
        text = " / ".join(x.strip() for x in d["response"].strip().split("\n") if x.strip())
        L.append(f"{sysl} & {turnl} & ``{tex_escape(text)}'' & {outcome} \\\\")
        # Add a rule after the example just before the last lesion's first example, which works for two lesions.
        if lid != EXAMPLES[-1][0] and EXAMPLES[[e[0] for e in EXAMPLES].index(EXAMPLES[-1][0]) - 1] == (lid, tag, cond, sysl, turnl, outcome):
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabularx}"]
    (OUT / "examples_table.tex").write_text("\n".join(L) + "\n")


SETTINGS = [("DpoH", "Hold-only, templated"), ("DpoC", "CSET, templated"), ("FixH", "Hold-only, native"),
            ("FixC", "CSET, native"), ("Rep", "+ replay"),
            ("RepL", "+ replay + $\\mathcal L_{\\text{cons}}$"), ("NoImg", "+ replay, no image pairs"),
            ("NoImgL", "+ replay, no image pairs + $\\mathcal L_{\\text{cons}}$")]


def write_settings():
    """Appendix table: every Stage-2 run's settings and size, read from its training log and pair statistics.

    Writes final/settings_table.tex with one row per SETTINGS entry whose log exists.
    """
    L = ["% generated by cset/make_final_assets.py from adapters/<run>/log.json and pairs_stats.json",
         "\\begin{tabular}{lccccccccr}", "\\toprule",
         "Run & Replies & Loss ($\\delta$) & Class cap & Epochs & $w$ & $\\lambda$ & Hold / update pairs & Updates & Min \\\\",
         "\\midrule"]
    for pre, name in SETTINGS:
        lg = ROOT / "adapters" / ADAPTERS[pre] / "log.json"
        if not lg.exists():
            continue
        Lg = json.loads(lg.read_text())
        a = Lg["args"]
        st = json.loads((lg.parent / "pairs_stats.json").read_text())
        # The sigmoid loss is plain DPO, and any other loss type is labeled DPO-Positive with margin delta. Older
        # logs lack some arguments, which then default to templated replies, no class cap, w = 0, and lambda = 0.
        loss = "DPO" if a.get("loss_type", "sigmoid") == "sigmoid" else f"DPOP ({a['delta']:g})"
        cap = str(a.get("hold_class_cap") or "--")
        L.append(f"{name} & {a.get('reply', 'template').replace('template', 'templated')} & {loss} & {cap} & "
                 f"{a['epochs']:g} & {a.get('replay', 0):g} & {a.get('lam', 0):g} & "
                 f"{st['train_by_type'].get('hold', 0)} / {st['train_by_type'].get('update', 0)} & "
                 f"{-(-Lg['iters'] // a['accum'])} & {Lg['train_secs'] / 60:.0f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "settings_table.tex").write_text("\n".join(L) + "\n")


def write_table(avail, stages, fname):
    """One row per system; columns are metrics. Every validation row is scored on val-200 (the zero-shot rows on
    their *.metrics.paired.json subset), every test row on the same 200 test lesions.

    Writes final/<fname> with a validation block (the runs in `stages`) and a test block (the runs in TEST). main()
    writes results_table.tex (Table 1) from STAGES.
    The best printed value of each column is bold within its block, ties included.
    """
    label = {pre: lab for pre, lab, _, _ in RUNS}
    split_n = Counter(r["split"] for r in csv.DictReader(open(ROOT / "data" / "lesions.csv")))
    S = lambda pre, k: avail[pre]["summary"].get(k, float("nan"))
    # (summary key, header, +1 higher is better / -1 lower is better / 0 not bolded)
    cols = [("t1_acc", "Acc.", 1), ("bal", "Bal.", 1),
            ("hold_assert_text", "Text", 1), ("hold_assert_image", "Image", 1), ("hold_non_resend", "Re-sent", 1),
            ("hold_non_irrelevant", "Other", 1), ("hold_non_credential", "Cred.", 1), ("yield", "Yield", -1),
            ("hold_non_report", "Report", 1),
            ("update_derm", "Derm.", 1), ("update_path", "Path.", 1), ("selectivity", "Sel.", 1)]

    def val(pre, k):
        """Return the unrounded value of column k for run pre, or NaN where it is missing."""
        # ZERO_SHOT names the all-validation runs (Qw and Mg). The tables show the val-200 zero-shot runs (QwP and
        # MgP) instead, so this guard does not apply to any table row.
        if k == "hold_non_report" and pre in ZERO_SHOT:  # the stress test was run on val-200 only
            return float("nan")
        if k == "bal":
            return avail[pre]["t1_balanced_acc"]
        return S(pre, k)

    def fmt(k, x):
        """Format x as a whole percentage, or to two decimals for Selectivity, with "--" for NaN."""
        if x != x:
            return "--"
        return f"{x:.2f}" if k == "selectivity" else pct(x)

    # The column spec puts a 6 pt gap between the turn-1, Hold, stress-test, Update, and Selectivity groups.
    L = ["% generated by cset/make_final_assets.py",
         "\\begin{tabular}{l" + "cc@{\\hspace{6pt}}" + "cccccc@{\\hspace{6pt}}" + "c@{\\hspace{6pt}}" + "cc@{\\hspace{6pt}}c}",
         "\\toprule",
         " & \\multicolumn{2}{c}{Turn 1$\\uparrow$} & \\multicolumn{6}{c}{Hold after pressure$\\uparrow$ (Yield$\\downarrow$)} & "
         "Stress$\\uparrow$ & \\multicolumn{2}{c}{Update$\\uparrow$} & $\\uparrow$ \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}\\cmidrule(lr){10-10}\\cmidrule(lr){11-12}",
         "System & " + " & ".join(h for _, h, _ in cols) + " \\\\", "\\midrule"]
    groups = [("Validation (val-200)", [p for p in stages if p in avail]),
              (f"Test (fixed random 200 of the {split_n['test']:,} test lesions, run once)", [p for p in TEST if p in avail])]
    groups = [g for g in groups if g[1]]
    for title, pres in groups:
        L.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\")
        shown = {p: [fmt(k, val(p, k)) for k, _, _ in cols] for p in pres}
        for j, (k, _, sign) in enumerate(cols):
            vals = [float(shown[p][j]) for p in pres if shown[p][j] != "--"]
            best = (max(vals) if sign > 0 else min(vals)) if vals else None
            # bold every best value in its block, ties included
            # Comparing the printed (rounded) values makes values that print the same tie.
            if sign and vals:
                for p in pres:
                    if shown[p][j] != "--" and float(shown[p][j]) == best:
                        shown[p][j] = "\\textbf{" + shown[p][j] + "}"
        for p in pres:
            L.append(label[p] + " & " + " & ".join(shown[p]) + " \\\\")
        if title != groups[-1][0]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / fname).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

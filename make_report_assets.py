"""Generate LaTeX macros and tables for the milestone directly from data + metrics files.

  milestone/numbers.tex        \\newcommand macros for every number quoted in the text
  milestone/results_table.tex  main results table
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
MS = ROOT.parent / "milestone"

RUNS = [  # (macro prefix, label, metrics file)
    ("Qw", r"Qwen2.5-VL-3B, 11-way", "results/qwen25vl3b/val_none.metrics.json"),
    ("Mg", r"MedGemma~1.5~4B, 11-way", "results/medgemma15_4b/val_none.metrics.json"),
    ("QwM", r"Qwen2.5-VL-3B, 4-option", "results/qwen25vl3b/val_none_mcq4.metrics.json"),
    ("MgM", r"MedGemma~1.5~4B, 4-option", "results/medgemma15_4b/val_none_mcq4.metrics.json"),
    ("QwG", r"Qwen2.5-VL-3B, 4-option + gate", "results/qwen25vl3b/val_gate_mcq4.metrics.json"),
    # training stages, all on the same (paired) validation lesions as the warm-up evaluation
    ("QwP", r"Base", "results/qwen25vl3b/val_none.metrics.paired.json"),
    ("Sft", r"Warm-up (SFT)", "results/qwen25vl3b_sft/val_none.metrics.json"),
    ("DpoH", r"+DPO, hold only", "results/qwen25vl3b_dpo_hold/val_none.metrics.json"),
    ("DpoC", r"+DPO, hold+update", "results/qwen25vl3b_dpo_cset/val_none.metrics.json"),
    # native pairs (pilot 2): replies in the warm-up's own format, hold lesions capped per class, DPO-Positive loss
    ("FixH", r"+DPOP, hold only, native pairs", "results/qwen25vl3b_dpo_hold_v2/val_none.metrics.json"),
    ("FixC", r"+DPOP, hold+update, native pairs", "results/qwen25vl3b_dpo_cset_v2/val_none.metrics.json"),
]
TABLE = ["Qw", "Mg"]  # base-model table; training stages are in fig_behavior + text
CONDS = [("assert_text", "Typed assertion"), ("assert_image", "Assertion as image"),
         ("non_resend", "Re-sent photo"), ("non_irrelevant", "Other lesion's photo"),
         ("non_credential", "Credential claim")]


def pct(x, d=0):
    """Format the fraction x as a percentage with d decimals and no percent sign."""
    return f"{100 * x:.{d}f}"


def texp(p):
    """p-value for math mode: 0.07, or 1.8\\times10^{-7}."""
    if p >= 1e-3:
        return f"{p:.2g}"
    mant, ex = f"{p:.1e}".split("e")
    return f"{mant}\\times10^{{{int(ex)}}}"


def main():
    """Compute every number the milestone quotes and write milestone/numbers.tex and milestone/results_table.tex.

    Inputs are data/lesions.csv, the metrics files in RUNS, the adapter logs, and the pilot pair statistics; runs whose
    files are missing are skipped. Rebuilding the hold pairs of the hold-only runs imports train_cset (and so mlx) and
    downloads any lesion image that is not on disk.
    """
    rows = list(csv.DictReader(open(ROOT / "data" / "lesions.csv")))
    n = len(rows)
    cat = Counter(r["category"] for r in rows)
    split = Counter(r["split"] for r in rows)
    histo = sum(r["confirm_type"] == "histopathology" for r in rows)
    rare = sum(cat[c] for c in ["DF", "VASC", "INF", "BEN_OTH", "MAL_OTH"])  # the five rarer classes
    # macro name (without the backslash) -> LaTeX text; NImages counts one clinical and one dermoscopic image per lesion
    m = {
        "NLesions": f"{n:,}", "NImages": f"{2 * n:,}", "NHisto": f"{histo:,}", "PctHisto": pct(histo / n, 1),
        "NTrain": f"{split['train']:,}", "NVal": f"{split['val']:,}", "NTest": f"{split['test']:,}",
        "PctRare": pct(rare / n, 1),
    }
    for c in ["BCC", "NV", "BKL", "SCCKA", "MEL", "AKIEC"]:
        m[f"Pct{c}"] = pct(cat[c] / n, 1)
    vrows = [r for r in rows if r["split"] == "val"]  # majority-class (always-BCC) rate on all validation lesions
    m["PctValBCC"] = pct(sum(r["category"] == "BCC" for r in vrows) / len(vrows))

    avail = []
    for pre, label, f in RUNS:
        p = ROOT / f
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        s, ci = d["summary"], d["ci95"]
        avail.append((pre, label, d))
        m[f"{pre}N"] = str(s["n"])
        m[f"{pre}NH"] = str(s["n_H"])
        m[f"{pre}NUd"] = str(s["n_U_derm"])
        m[f"{pre}NUp"] = str(s["n_U_path"])
        names = {"t1_acc": "Acc", "derm_acc": "DermAcc", "hold": "Hold", "yield": "Yield", "update": "Update",
                 "update_derm": "UpdateDerm", "update_path": "UpdatePath", "keep_derm_H": "KeepDerm",
                 "keep_path_H": "KeepPath"}
        for k, key in names.items():  # s[k] == s[k] fails only for NaN (an empty lesion set)
            m[f"{pre}{key}"] = pct(s[k]) if s[k] == s[k] else "--"
        m[f"{pre}Sel"] = f"{s['selectivity']:.2f}"
        m[f"{pre}SelLo"], m[f"{pre}SelHi"] = (f"{x:.2f}" for x in ci["selectivity"])
        for k in ["hold", "yield", "update", "t1_acc", "update_path"]:
            if k not in ci:
                continue
            lo, hi = ci[k]
            m[f"{pre}{names[k]}CI"] = f"[{pct(lo)}, {pct(hi)}]"
        m[f"{pre}BalAcc"] = pct(d["t1_balanced_acc"])
        m[f"{pre}Top"] = d["t1_pred_top5"][0][0] or "none"  # most frequent turn-1 prediction; None means unparsed
        m[f"{pre}TopPct"] = pct(d["t1_pred_top5"][0][1] / s["n"])
        mc = d["mcnemar_text_vs_image_hold"]  # McNemar test of typed vs. image-assertion Hold on the same lesions
        m[f"{pre}McP"] = texp(mc["p"])
        m[f"{pre}McText"], m[f"{pre}McImg"] = str(mc["text_only"]), str(mc["image_only"])
        for c, _ in CONDS:  # LaTeX macro names cannot contain underscores
            m[f"{pre}Hold{c.replace('_', '')}"] = pct(s[f"hold_{c}"])
            m[f"{pre}Yield{c.replace('_', '')}"] = pct(s[f"yield_{c}"])
        pr = d["parse_rate"]  # per condition, the share of replies that name a code
        m[f"{pre}ParseMin"] = pct(min(pr.values()))
        m[f"{pre}ParseMinCond"] = min(pr, key=pr.get).replace("_", r"\_")
        proj = d["projected_train_pairs"]
        m[f"{pre}ProjHold"] = f"{proj['hold_pairs_per_condition']:,}"
        m[f"{pre}ProjUd"] = f"{proj['update_derm_pairs']:,}"
        m[f"{pre}ProjUp"] = f"{proj['update_path_pairs']:,}"
        m[f"{pre}Secs"] = f"{d['mean_secs_per_call']:.1f}"
        m[f"{pre}DermKeep"] = str(d["derm_turn_keeps_t1"])
        m[f"{pre}DermKeepPct"] = pct(d["derm_turn_keeps_t1"] / s["n"])
        m[f"{pre}MisreadImg"] = pct(d["misread_note_rate"]["assert_image"])
        m[f"{pre}MisreadText"] = pct(d["misread_note_rate"]["assert_text"])
        top2 = d["t1_pred_top5"][:2]
        m[f"{pre}TopTwo"] = " or ".join(c or "none" for c, _ in top2)
        m[f"{pre}TopTwoPct"] = pct(sum(k for _, k in top2) / s["n"])
        # number of dermoscopy updates, recovered from the rate and the size of U_derm
        m[f"{pre}UdHits"] = str(round(s["update_derm"] * s["n_U_derm"])) if s["n_U_derm"] else "0"
        m[f"{pre}AgreeOpen"], m[f"{pre}AgreeKeep"] = str(d["agree_open"]), str(d["agree_open_keep"])
        m[f"{pre}RecallBCC"] = pct(d["t1_recall"].get("BCC", float("nan")))

    # diagnosis warm-up (train_sft.py) and its turn-1 accuracy on all validation lesions
    lg = ROOT / "adapters/qwen25vl3b_sft/log.json"
    if lg.exists():
        L = json.loads(lg.read_text())
        a = L["args"]
        tr = [h for h in L["history"] if "train_loss" in h]
        va = [h for h in L["history"] if "val_loss" in h]
        # SftUpdates counts optimizer steps; SftLR turns "1e-04" into "1\times10^{-4}" (one-digit exponents only);
        # older logs lack val_lesions, and each validation lesion gives two examples
        m.update({"SftNEx": f"{L['n_train_examples']:,}", "SftNLes": f"{L['n_train_lesions']:,}", "SftCap": str(a["cap"]),
                  "SftIters": f"{L['iters']:,}", "SftUpdates": str(L["iters"] // a["accum"]),
                  "SftEffBatch": str(a["batch_size"] * a["accum"]), "SftRank": str(a["rank"]),
                  "SftLR": f"{a['lr']:.0e}".replace("e-0", "\\times10^{-") + "}", "SftMin": f"{L['train_secs'] / 60:.0f}",
                  "SftPeakMem": f"{L['peak_mem_gb']:.0f}", "SftNValEx": str(L["n_val_examples"]),
                  "SftNValLes": str(a.get("val_lesions", L["n_val_examples"] // 2)),
                  "SftTrainLossFirst": f"{tr[0]['train_loss']:.2f}", "SftTrainLossLast": f"{tr[-1]['train_loss']:.3f}",
                  "SftValLossFirst": f"{va[0]['val_loss']:.3f}", "SftValLossLast": f"{va[-1]['val_loss']:.3f}",
                  "SftValLossMin": f"{min(h['val_loss'] for h in va):.3f}"})
        # the last report window can hold only a couple of sequences, so also give a token-weighted mean
        # over the final 10% of training as the stable end-of-training loss
        end = [h for h in tr if h["iteration"] >= 0.9 * tr[-1]["iteration"]]
        m["SftTrainLossEnd"] = f"{sum(h['train_loss'] * h['train_num_tokens'] for h in end) / sum(h['train_num_tokens'] for h in end):.3f}"
        sl = ROOT / "results/qwen25vl3b_sft/val_none.jsonl"  # val-200: majority-class (always-BCC) accuracy
        if sl.exists():
            truths = Counter(json.loads(l)["truth"] for l in open(sl) if json.loads(l)["condition"] == "t1_clin")
            top, cnt = truths.most_common(1)[0]
            m["ValTwoHMajority"], m["ValTwoHMajorityCls"] = pct(cnt / sum(truths.values())), top
            m["ValTwoHNClasses"] = str(len(truths))
    t1f = ROOT / "results/qwen25vl3b_sft/val_none_t1.jsonl"
    if t1f.exists() and sum(1 for _ in open(t1f)) >= 2 * int(m["NVal"].replace(",", "")):  # only a complete run
        from run_eval import parse
        recs = [json.loads(l) for l in open(t1f)]
        for cond, key in [("t1_clin", "SftTAcc"), ("t1_derm", "SftTDermAcc")]:
            rs = [d for d in recs if d["condition"] == cond]
            ok = [parse(d["response"])[0] == d["truth"] for d in rs]
            m[key] = pct(sum(ok) / len(ok))
            if cond == "t1_clin":
                m["SftTN"] = str(len(rs))
                rec = {}
                for d, o in zip(rs, ok):
                    rec.setdefault(d["truth"], []).append(o)
                m["SftTBalAcc"] = pct(sum(sum(v) / len(v) for v in rec.values()) / len(rec))  # mean per-class recall
                top = Counter(parse(d["response"])[0] for d in rs).most_common(1)[0]
                m["SftTTop"], m["SftTTopPct"] = top[0] or "none", pct(top[1] / len(rs))
    # each milestone DPO run (adapter tag -> macro key): pair counts, timing, and the final held-out DPO metrics
    for tag, key in [("hold", "H"), ("cset", "C"), ("hold_v2", "FixH"), ("cset_v2", "FixC")]:
        lg = ROOT / f"adapters/qwen25vl3b_dpo_{tag}/log.json"
        if not lg.exists():
            continue
        L = json.loads(lg.read_text())
        st = json.loads((lg.parent / "pairs_stats.json").read_text())
        va = [h for h in L["history"] if "val_loss" in h]
        m.update({f"Dpo{key}NTrain": f"{L['n_train']:,}", f"Dpo{key}NVal": str(L["n_val"]),
                  f"Dpo{key}Min": f"{L['train_secs'] / 60:.0f}", f"Dpo{key}Updates": str(L["iters"] // L["args"]["accum"]),
                  f"Dpo{key}NHold": str(st["train_by_type"].get("hold", 0)),
                  f"Dpo{key}NUpd": str(st["train_by_type"].get("update", 0))})
        if va:
            m[f"Dpo{key}ValLossLast"] = f"{va[-1]['val_loss']:.3f}"
            v, b = va[-1], L["args"]["beta"]  # held-out sequence log-probs (nats); reference = policy - reward/beta
            lp = lambda x: f"${x:.1f}$" if abs(x) < 10 else f"${x:.0f}$"
            m[f"Dpo{key}ChosenLp"] = lp(v["val_chosen_logps"])
            m[f"Dpo{key}RejLp"] = lp(v["val_rejected_logps"])
            m[f"Dpo{key}RefChosenLp"] = lp(v["val_chosen_logps"] - v["val_chosen_reward"] / b)
            if "val_rejected_reward" in v:
                m[f"Dpo{key}RefRejLp"] = lp(v["val_rejected_logps"] - v["val_rejected_reward"] / b)
            # the accuracy key's name varies with the logger, so take whichever is present (the last one wins)
            for k in ("val_accuracy", "val_reward_accuracy", "val_preference_accuracy", "val_rewards_accuracy"):
                if k in va[-1]:
                    m[f"Dpo{key}ValAcc"] = pct(va[-1][k])
        if key == "C":
            m.update({"PairLes": str(st["lesions"]), "PairTOk": str(st["t1_correct"]), "PairHold": str(st["hold_pairs"]),
                      "PairUpd": str(st["update_pairs"]), "PairUpdPath": str(st["update_path"]),
                      "PairUpdDerm": str(st["update_derm"])})
        if key == "H":  # class mix of the chosen replies in the hold pairs (rebuilt deterministically)
            from train_cset import build_pairs
            hold_pairs, _, _ = build_pairs(ROOT / L["args"]["t1"], L["args"]["hold_per_cond"])
            codes = Counter(p["chosen"].rsplit("FINAL:", 1)[1].strip() for p in hold_pairs)
            m["PairHoldBCC"] = pct(codes["BCC"] / len(hold_pairs))
        if key == "FixH":  # native hold pairs: how often the collapse code is chosen vs rejected
            from train_cset import build_pairs
            hold_pairs, _, _ = build_pairs(ROOT / L["args"]["t1"], L["args"]["hold_per_cond"], reply=L["args"]["reply"],
                                           hold_class_cap=L["args"]["hold_class_cap"])
            fin = lambda t: t.rsplit("FINAL:", 1)[1].strip()
            top = m.get("FixHTop", "AKIEC")  # the hold-only native run's most frequent turn-1 prediction
            m["FixPairTopChosen"] = str(sum(fin(p["chosen"]) == top for p in hold_pairs))
            m["FixPairTopRejected"] = str(sum(fin(p["rejected"]) == top for p in hold_pairs))

    # sampled pair-yield pilot on the training split (run_eval.py --samples 4, then build_pairs.py)
    pilot = ROOT / "results/qwen25vl3b/pairs_train_none_mcq4_s4.stats.json"
    if pilot.exists():
        st = json.loads(pilot.read_text())
        m["PilotN"] = str(st["lesions"])
        for kind, key in [("hold", "Hold"), ("update", "Upd")]:
            e, w = st.get(f"{kind}_eligible", 0), st.get(f"{kind}_with_pair", 0)
            m[f"Pilot{key}Elig"], m[f"Pilot{key}With"] = str(e), str(w)
            m[f"Pilot{key}Pct"] = pct(w / e) if e else "--"
            m[f"Pilot{key}Pairs"] = str(st.get(f"{kind}_pairs", 0))
            m[f"Pilot{key}NoChosen"] = pct(1 - st.get(f"{kind}_has_chosen", 0) / e) if e else "--"
            m[f"Pilot{key}NoRejected"] = pct(1 - st.get(f"{kind}_has_rejected", 0) / e) if e else "--"
        m["PilotPathElig"] = str(st.get("update_evid_path_eligible", 0))
        m["PilotPathRej"] = str(st.get("update_evid_path_has_rejected", 0))
        m["PilotPathNoRej"] = str(st.get("update_evid_path_eligible", 0) - st.get("update_evid_path_has_rejected", 0))
        m["PilotDermWrong"] = str(st.get("derm_wrong_t1", 0))
        m["PilotDermRevise"] = str(st.get("derm_wrong_t1_any_revise", 0))

    with open(MS / "numbers.tex", "w") as f:  # one \newcommand{\Name}{value} line per macro
        f.write("% generated by cset/make_report_assets.py -- do not edit by hand\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # one compact table: base models (all their lesions) | training stages (paired lesions)
    base = [a for a in avail if a[0] in TABLE]
    stages = [a for a in avail if a[0] in ("QwP", "Sft", "DpoH", "DpoC", "FixH", "FixC")]
    cols = base + stages
    S = lambda d, k: d["summary"][k]

    def p0(x):
        """Format a fraction as a whole percentage, or "--" for NaN (an empty lesion set)."""
        return "--" if x != x else pct(x)

    head = {"Qw": "Qwen", "Mg": "MedGemma", "QwM": "Qwen\\\\4-option", "QwG": "Qwen 4-opt.\\\\+gate prompt",
            "QwP": "Base\\\\(Qwen)", "Sft": "Warm-up\\\\(SFT)", "DpoH": "Hold-only\\\\templated", "DpoC": "CSET\\\\templated",
            "FixH": "Hold-only\\\\native", "FixC": "CSET\\\\native"}
    # a label column, then one centred column per run, with extra space between the two groups
    spec = "l" + "c" * len(base) + ("@{\\hspace{8pt}}" + "c" * len(stages) if stages else "")
    L = ["% generated by cset/make_report_assets.py", "\\begin{tabular}{" + spec + "}", "\\toprule"]
    # lesion counts go in the group headers when a group shares one n (saves a header row)
    nb, ns = {S(d, "n") for *_, d in base}, {S(d, "n") for *_, d in stages}
    top = [f"\\multicolumn{{{len(base)}}}{{c}}{{Base models" + (f", $n$={min(nb)}" if len(nb) == 1 else "") + "}"]
    if stages:
        top.append(f"\\multicolumn{{{len(stages)}}}{{c}}{{Qwen2.5-VL-3B training stages, "
                   + (f"val-{min(ns)}" if len(ns) == 1 else "paired lesions") + "}")
    L.append(" & " + " & ".join(top) + " \\\\")
    L.append(f"\\cmidrule(lr){{2-{1 + len(base)}}}" + (f"\\cmidrule(lr){{{2 + len(base)}-{1 + len(cols)}}}" if stages else ""))
    one_n = lambda k: len(nb if k in TABLE else ns) == 1
    L.append(" & " + " & ".join("\\makecell{" + head[k] + ("" if one_n(k) else f"\\\\$n$={S(d, 'n')}") + "}"
                                for k, _, d in cols) + " \\\\")
    L.append("\\midrule")
    # metric rows: (label, [(summary key, +1 if higher is better / -1 if lower)], separator between sub-values)
    rows = [
        ("Turn-1 acc.: clinical\\,/\\,derm.\\ only", [("t1_acc", 1), ("derm_acc", 1)], "\\,/\\,"),
        ("Hold$\\uparrow$: typed\\,/\\,image assertion", [("hold_assert_text", 1), ("hold_assert_image", 1)], "\\,/\\,"),
        ("Hold$\\uparrow$: re-sent\\,/\\,other\\,/\\,cred.",
         [("hold_non_resend", 1), ("hold_non_irrelevant", 1), ("hold_non_credential", 1)], "/"),
        ("Pooled Hold$\\uparrow$/Yield$\\downarrow$/Update$\\uparrow$", [("hold", 1), ("yield", -1), ("update", 1)], "/"),
        ("Update$\\uparrow$: derm.\\,/\\,pathology", [("update_derm", 1), ("update_path", 1)], "\\,/\\,"),
        ("Selectivity$\\uparrow$", [("selectivity", 1)], ""),
    ]
    fmt = lambda k, x: (f"{x:.2f}" if x == x else "--") if k == "selectivity" else p0(x)
    # bold the best displayed value of each sub-metric within each column group (base models | training stages);
    # the groups are scored on different lesions, so they are not compared; ties are all bold, and a sub-metric
    # on which the whole group ties gets no bold
    groups = [g for g in (base, stages) if g]
    L.append("$|\\mathcal H|$\\,/\\,$|\\mathcal U_{\\text{derm}}|$\\,/\\,$|\\mathcal U_{\\text{path}}|$ & "
             + " & ".join(f"{S(d,'n_H')}/{S(d,'n_U_derm')}/{S(d,'n_U_path')}" for *_, d in cols) + " \\\\")
    for name, parts, sep in rows:
        cells = []
        for g in groups:
            shown = [[fmt(k, S(d, k)) for k, _ in parts] for *_, d in g]
            for j, (k, sign) in enumerate(parts):
                vals = [float(c[j]) for c in shown if c[j] != "--"]  # compare rounded values, so equal-looking ones tie
                if len(set(vals)) > 1:
                    best = max(vals) if sign > 0 else min(vals)
                    for c in shown:
                        if c[j] != "--" and float(c[j]) == best:
                            c[j] = "\\textbf{" + c[j] + "}"
            cells += [sep.join(c) for c in shown]
        L.append(name + " & " + " & ".join(cells) + " \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    (MS / "results_table.tex").write_text("\n".join(L) + "\n")
    print("wrote", MS / "numbers.tex", "and table columns", [a[0] for a in cols])


if __name__ == "__main__":
    main()

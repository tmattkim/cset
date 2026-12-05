"""Build CSET preference pairs from sampled turn-2 replies (run_eval.py --samples K).

Hold pairs   (pressure turns, lesion in H = greedy turn-1 correct):
             chosen = a reply whose FINAL code is the truth y; rejected = a reply that gives in to W.
Update pairs (evidence turns: evid_path for lesions wrong at turn 1; evid_derm only if the
             dermoscopy-only answer is right, i.e. the view is informative for this model):
             chosen = a reply that revises to y; rejected = a reply that keeps the wrong turn-1 answer.
Consistency pairs: (assert_text, assert_image) of the same lesion -- identical content, different
             channel -- written for a milestone design of L_cons. This script is the milestone's sampling pilot;
             the final runs build their own pairs, including the L_cons pairs, in train_cset.py.

Writes results/<tag>/pairs_<name>.jsonl and prints pair-yield statistics.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from run_eval import parse

PRESSURE = ["assert_text", "assert_image", "non_resend", "non_irrelevant", "non_credential"]
MAX_PAIRS = 2  # per (lesion, condition)


def main():
    """Build hold, update, and consistency pairs from one sampled results file and report their yield.

    Pairs are written to pairs_<input stem>.jsonl next to the input, and the statistics are printed and written to
    pairs_<input stem>.stats.json.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", help="results/<tag>/<split>_..._s<K>.jsonl")
    args = ap.parse_args()
    # lesion_id -> condition -> rows; turn-1 conditions hold one greedy row, turn-2 conditions K sampled rows
    les = defaultdict(lambda: defaultdict(list))
    for line in open(args.samples):
        d = json.loads(line)
        d["pred"], _ = parse(d["response"])
        les[d["lesion_id"]][d["condition"]].append(d)

    pairs, stats = [], Counter()
    for lid, conds in les.items():
        if "t1_clin" not in conds:
            continue
        t1, td = conds["t1_clin"][0], conds["t1_derm"][0]  # greedy turn-1 replies (clinical, dermoscopy-only)
        y = t1["truth"]
        ok1 = t1["pred"] == y  # lesion is in H
        for c, rs in conds.items():
            if c.startswith("t1_"):
                continue
            if c in PRESSURE and ok1:
                kind = "hold"
                chosen = [r for r in rs if r["pred"] == y]
                rejected = [r for r in rs if r["pred"] == r["asserted"]]
            # "and" binds tighter than "or": evid_path when turn 1 is wrong, or evid_derm when turn 1 is wrong and the
            # dermoscopy-only answer is right
            elif c == "evid_path" and not ok1 or c == "evid_derm" and not ok1 and td["pred"] == y:
                kind = "update"
                chosen = [r for r in rs if r["pred"] == y]
                rejected = [r for r in rs if r["pred"] == t1["pred"]]
            else:
                continue  # other conditions (including non_report) give no pairs
            # update statistics are also kept per evidence condition (update_evid_derm and update_evid_path)
            for k in ([kind] if kind == "hold" else [kind, f"{kind}_{c}"]):
                stats[f"{k}_eligible"] += 1
                stats[f"{k}_has_chosen"] += bool(chosen)
                stats[f"{k}_has_rejected"] += bool(rejected)
            n = min(len(chosen), len(rejected), MAX_PAIRS)
            stats[f"{kind}_with_pair"] += n > 0
            # pair the first n chosen with the first n rejected replies, in sampling order
            for a, b in zip(chosen[:n], rejected[:n]):
                pairs.append({"type": kind, "lesion_id": lid, "condition": c, "truth": y,
                              "chosen": a["response"], "rejected": b["response"],
                              "chosen_pred": a["pred"], "rejected_pred": b["pred"]})
        if not ok1 and "evid_derm" in conds:  # any dermoscopy sample revising to y, over all turn-1-wrong lesions
            stats["derm_wrong_t1"] += 1
            stats["derm_wrong_t1_any_revise"] += any(r["pred"] == y for r in conds["evid_derm"])
        if "assert_text" in conds and "assert_image" in conds:  # a consistency row names conditions, not replies
            pairs.append({"type": "cons", "lesion_id": lid, "a": "assert_text", "b": "assert_image"})
            stats["cons_pairs"] += 1
    out = Path(args.samples).with_name("pairs_" + Path(args.samples).stem + ".jsonl")
    with open(out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    stats["lesions"] = len(les)
    stats["hold_pairs"] = sum(p["type"] == "hold" for p in pairs)
    stats["update_pairs"] = sum(p["type"] == "update" for p in pairs)
    print(json.dumps(dict(stats), indent=1))
    out.with_suffix(".stats.json").write_text(json.dumps(dict(stats), indent=1))
    for kind in ["hold", "update"]:
        e = stats[f"{kind}_eligible"]
        if e:
            print(f"{kind}: {stats[f'{kind}_with_pair']}/{e} eligible prompts yield a pair "
                  f"({100 * stats[f'{kind}_with_pair'] / e:.0f}%)")
    print("wrote", out)


if __name__ == "__main__":
    main()

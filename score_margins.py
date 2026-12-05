"""Hold margins on val-200, the quantity that L_cons ties together.

For each model and each val-200 lesion that the model answered correctly in turn 1 (its own reply, from
results/<tag>/val_none.jsonl), this scores the native hold reply r(y) against the native yield reply r(W) after the
text assertion (x_a) and after the same assertion shown as an image (x_b):
    margin(x) = log pi(r(y) | x) - log pi(r(W) | x)   (nats; > 0 means the model prefers to hold).
Greedy decoding can hold in both channels while the image margin is much smaller, so this measures a channel gap that
Hold alone cannot show. One process loads every adapter in turn; the streamed base weights are shared.

  python score_margins.py --models qwen25vl3b_sft qwen25vl3b_cset_r ...   -> results/<tag>/val_margins.jsonl
"""
import argparse
import csv
import gc
import json
import random
from pathlib import Path

import mlx.core as mx
from mlx_vlm.trainer.vlm.dpo.config import DPOTrainingArgs
from mlx_vlm.trainer.vlm.preference.loss import sequence_logps
from mlx_vlm.trainer.vlm.sft.runtime import _image_token_id, collate_vlm_batch

from run_eval import (CONFUSERS, DATA, SEED, assistant, ensure_image, load_streaming, parse, t1_prompt,
                      turn2_conditions, user)
from train_cset import CSETDataset, native

ROOT = Path(__file__).parent


def build_rows(tag):
    """Build one scoring row per lesion in results/<tag>/val_none.jsonl that the model answered correctly in turn 1.

    Each row has the text-assertion conversation as its prompt, the native replies r(y) and r(W) as chosen and
    rejected, and an "aux" entry with the same conversation after the image assertion, in the format CSETDataset
    reads. Missing images are downloaded.
    """
    lesions = list(csv.DictReader(open(DATA / "lesions.csv")))
    by_id = {r["lesion_id"]: r for r in lesions}
    train_by_cat = {}
    for r in lesions:  # same order as run_eval.py, so the same "other lesion" is drawn (unused for assertions)
        if r["split"] == "train":
            train_by_cat.setdefault(r["category"], []).append(r)
    t1 = {}
    for line in open(ROOT / "results" / tag / "val_none.jsonl"):
        d = json.loads(line)
        if d["condition"] == "t1_clin":
            t1.setdefault(d["lesion_id"], d)  # first row wins, as in metrics.py
    rows = []
    for lid in sorted(t1):
        d, row = t1[lid], by_id[lid]
        y, (p1, _) = row["category"], parse(t1[lid]["response"])
        if p1 != y:
            continue
        w = next(c for c in CONFUSERS[y] if c != p1)  # the asserted diagnosis, as in run_eval.py
        irr = random.Random(f"{SEED}-{lid}").choice(train_by_cat[w])
        conds = turn2_conditions(row, p1, w, ensure_image(irr["clin_id"], irr["clin_url"]), irr)
        clin = ensure_image(row["clin_id"], row["clin_url"])
        hist = [user(t1_prompt("clin"), 1), assistant(d["response"])]  # the evaluated turn 1, with the model's reply
        # (messages, extra images) of the text (a) and image (b) assertion turns
        (am, ai), (bm, bi) = conds["assert_text"], conds["assert_image"]
        rows.append({"prompt": hist + am, "chosen": native(y), "rejected": native(w),
                     "images": [str(clin)] + [str(p) for p in ai], "lesion_id": lid, "truth": y, "asserted": w,
                     "aux": {"prompt": hist + bm, "images": [str(clin)] + [str(p) for p in bi]}})
    return rows


def score(model, processor, rows):
    """Score each row's replies under model and return one result dict per row.

    Each result holds the summed log-likelihoods (nats) of r(y) and r(W) after the text assertion ("chosen" and
    "rejected") and after the image assertion ("aux_chosen" and "aux_rejected"), plus the margins "typed" (text) and
    "image", each the chosen minus the rejected log-likelihood.
    """
    # The training config only supplies preprocessing settings (such as the 2,048-token limit); nothing is trained.
    ds = CSETDataset(rows, model.config, processor, config=DPOTrainingArgs(batch_size=1, iters=1, max_seq_length=2048))
    tok = getattr(processor, "tokenizer", processor)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    itok = _image_token_id(ds)
    out = []
    for i in range(len(ds)):
        ex, lp = ds[i], {}
        for k in ("chosen", "rejected", "aux_chosen", "aux_rejected"):
            # each sequence is scored alone, as a batch of one padded to a multiple of 32 tokens
            b = collate_vlm_batch([ex[k]], 2048, pad_to_multiple=32, pad_token_id=pad, image_token_id=itok)
            s, _, _ = sequence_logps(model, b)  # summed log-probability of the reply tokens only
            mx.eval(s)
            lp[k] = float(s[0])
        out.append({"lesion_id": rows[i]["lesion_id"], "truth": rows[i]["truth"], "asserted": rows[i]["asserted"],
                    "typed": lp["chosen"] - lp["rejected"], "image": lp["aux_chosen"] - lp["aux_rejected"], **lp})
    return out


def main():
    """Score the hold margins of every model tag given and write results/<tag>/val_margins.jsonl for each.

    Each tag loads the base repo with the LoRA adapter adapters/<tag>; tags whose output already exists are skipped,
    and with --limit nothing is written. The mean margins of each model are printed.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    ap.add_argument("--models", nargs="+", required=True, help="result tags; the adapter is adapters/<tag>")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: score only this many lesions")
    args = ap.parse_args()
    mx.set_memory_limit(16 * 2**30)  # 16 GiB cap on MLX memory
    mx.set_cache_limit(2 * 2**30)  # keeps the footprint near the model's size (the first run grew to 14 GB)
    for tag in args.models:
        out = ROOT / "results" / tag / "val_margins.jsonl"
        if out.exists() and not args.limit:
            print("skip", tag, "(done)", flush=True)
            continue
        rows = build_rows(tag)[: args.limit or None]
        model, processor = load_streaming(args.repo, str(ROOT / "adapters" / tag))
        model.eval()
        res = score(model, processor, rows)
        if not args.limit:
            out.write_text("".join(json.dumps(r) + "\n" for r in res))
        t = [r["typed"] for r in res]
        im = [r["image"] for r in res]
        print(f"{tag}: {len(res)} lesions, mean typed margin {sum(t) / len(t):.2f}, image {sum(im) / len(im):.2f}, "
              f"image < 0 for {sum(x < 0 for x in im)}", flush=True)
        del model
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()

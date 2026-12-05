"""Diagnosis warm-up: LoRA SFT of the VLM on training-split lesions (no pushback, no evidence turns).

Each training lesion gives two single-turn examples, the turn-1 prompt of run_eval.py (11-way) with
its clinical photo and with its dermoscopic image; the target is a one-line answer ending in
'FINAL: <CODE>'. Loss is cross-entropy on the assistant tokens only (L_SFT in the paper). Every class is capped
at --cap lesions (150), which trims the six largest classes (BCC, NV, BKL, SCCKA, MEL, and AKIEC), so the warm-up
does not just learn the majority class. The base weights stay 4-bit and frozen
(QLoRA-style), as does the vision encoder; only rank-r LoRA adapters (r = 16 and alpha = 2r = 32 by default) on
every attention and MLP projection of the language model are trained.

Writes adapters/<name>/adapters.safetensors (+ adapter_config.json) and adapters/<name>/log.json.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx_vlm.trainer.api import Trainer
from mlx_vlm.trainer.common.model import prepare_model_for_training
from mlx_vlm.trainer.vlm.config import VLMTrainingArgs

from prepare_data import CATEGORIES
from run_eval import DATA, SEED, ensure_image, load_streaming, t1_prompt

ROOT = Path(__file__).parent


def target(code):
    """Return the SFT target r(code), the one-line answer that names the class and ends in 'FINAL: <code>'."""
    return f"The appearance is most consistent with {CATEGORIES[code]}.\nFINAL: {code}"


def example(row, view):
    """Return one single-turn SFT example, the turn-1 prompt on the lesion's "clin" or "derm" image with the target.

    The image is downloaded first if it is not on disk.
    """
    img = ensure_image(row[f"{view}_id"], row[f"{view}_url"])
    return {"messages": [{"role": "user", "content": t1_prompt(view)},
                         {"role": "assistant", "content": target(row["category"])}],
            "images": [str(img)], "lesion_id": row["lesion_id"], "view": view}


def build(split, cap, limit, rng):
    """Return (examples, lesions) for one split, with two examples (clinical and dermoscopic) per kept lesion.

    cap keeps at most that many lesions per class and limit at most that many lesions overall (0 means no limit);
    rng drives every shuffle, so the selection and order are reproducible.
    """
    rows = [r for r in csv.DictReader(open(DATA / "lesions.csv")) if r["split"] == split]
    by = {}
    for r in sorted(rows, key=lambda r: r["lesion_id"]):  # sorted, so the result depends only on rng
        by.setdefault(r["category"], []).append(r)
    keep = []
    for c in sorted(by):
        rs = by[c][:]
        rng.shuffle(rs)
        keep += rs[:cap] if cap else rs  # a random subset of each class; at cap 150 this trims the six largest
    rng.shuffle(keep)
    if limit:
        keep = keep[:limit]
    out = [example(r, v) for r in keep for v in ("clin", "derm")]
    rng.shuffle(out)
    return out, keep


def main():
    """Build the training and validation examples and run Stage-1 LoRA SFT of the base model.

    Writes adapters/<name>/adapters.safetensors with adapter_config.json (also saved every quarter of the run) and,
    at the end, log.json with the arguments, class counts, timing, peak memory, and loss history.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    ap.add_argument("--name", default="qwen25vl3b_sft")
    ap.add_argument("--cap", type=int, default=150, help="max training lesions per class (0 = all)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many lesions")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=0, help="overrides --epochs")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps (effective batch = batch_size*accum)")
    ap.add_argument("--mem_gb", type=float, default=20, help="MLX memory limit; keeps the run from pushing the OS into swap")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--val_lesions", type=int, default=30, help="validation lesions for held-out loss")
    args = ap.parse_args()

    mx.set_memory_limit(int(args.mem_gb * 2**30))  # GB to bytes
    mx.set_cache_limit(2 * 2**30)  # at most 2 GB of freed buffers kept for reuse
    rng = random.Random(SEED)
    train, kept = build("train", args.cap, args.limit, rng)
    # held-out loss on a few validation lesions of any class (no cap), with a separate seed
    val, _ = build("val", 0, args.val_lesions, random.Random(SEED + 1))
    iters = args.iters or int(args.epochs * len(train) / args.batch_size)  # micro-batches
    out = ROOT / "adapters" / args.name
    out.mkdir(parents=True, exist_ok=True)
    counts = {c: sum(r["category"] == c for r in kept) for c in CATEGORIES}
    print(f"{len(train)} train examples from {len(kept)} lesions {counts}; {len(val)} val; {iters} iters", flush=True)

    model, processor = load_streaming(args.repo)
    # For LoRA, mlx-vlm freezes the 4-bit base (vision encoder included) and by default adds adapters to every
    # Linear layer of the language model, here the q, k, v, o, gate, up, and down projections of all 36 layers.
    # alpha = 2r (32 at r = 16), so the update (alpha / r) B A is scaled by 2; B starts at 0.
    model = prepare_model_for_training(model, train_type="lora", lora_rank=args.rank,
                                       lora_alpha=2.0 * args.rank, lora_dropout=0.05)
    updates = max(1, iters // args.accum)  # optimizer steps, the unit of the learning-rate schedule
    warm = max(1, updates // 20)
    # linear warm-up over the first 5% of steps from about 0 to lr, then cosine decay to 0.1 * lr
    sched = optim.join_schedules([optim.linear_schedule(1e-7, args.lr, warm),
                                  optim.cosine_decay(args.lr, max(1, updates - warm), 0.1 * args.lr)], [warm])
    # train_on_completions limits the loss to the assistant answer, so it is L_SFT; grad_checkpoint saves memory
    settings = VLMTrainingArgs(batch_size=args.batch_size, iters=iters, max_seq_length=1024,
                               gradient_accumulation_steps=args.accum, grad_checkpoint=True,
                               train_on_completions=True, steps_per_report=20,
                               steps_per_eval=max(10, iters // 8), val_batches=-1,
                               steps_per_save=max(10, iters // 4), adapter_file=str(out / "adapters.safetensors"))
    trainer = Trainer(model, settings, optimizer=optim.AdamW(learning_rate=sched, weight_decay=0.01),
                      task="vlm", algorithm="sft", train_dataset=train, eval_dataset=val,
                      processing_class=processor, seed=SEED)
    t = time.time()
    metrics = trainer.train()
    secs = time.time() - t
    log = {"args": vars(args), "peak_mem_gb": mx.get_peak_memory() / 2**30, "n_train_examples": len(train), "n_train_lesions": len(kept), "class_counts": counts,
           "n_val_examples": len(val), "iters": iters, "train_secs": secs,
           "final": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
           "history": [{k: (float(v) if isinstance(v, (int, float, mx.array)) else v) for k, v in h.items()}
                       for h in trainer.log_history]}
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {secs / 60:.1f} min, peak MLX memory {mx.get_peak_memory() / 2**30:.1f} GB -> {out}", flush=True)


if __name__ == "__main__":
    main()

"""Preference stage of CSET (Stage 2): DPO from the diagnosis warm-up, with optional L_cons and turn-1 replay.

Pairs are built on training lesions from the warm-up model's own greedy turn-1 replies
(run_eval.py --split train --t1_only --adapter adapters/<sft>), so every prompt is exactly the
conversation the model would see at evaluation time (same turn-2 wording, images, asserted W).

  hold pairs    (turn 1 correct, each of the 5 pressure conditions):   chosen K(y)  vs rejected R(W)
  update pairs  (turn 1 wrong; evid_path if histopathology-confirmed,
                 evid_derm if the dermoscopy-only answer is right):    chosen R(y)  vs rejected K(t1)

K(c) "keep" and R(c) "revise" are two fixed reply templates shared by every pair, so chosen and
rejected differ only in the decision and the model can only lower the loss by learning *when* to
revise. --mode hold trains on hold pairs only (standard anti-sycophancy DPO, the baseline);
--mode cset adds the update pairs. The policy starts from the warm-up adapter and the frozen
reference is the warm-up model. --reply native replaces both templates with the warm-up's own one-line answer, so
chosen and rejected differ only in the diagnosis; pilot 2 and the final runs use it with DPO-Positive
(--loss_type dpop --delta 5).

Per pair, cset_loss computes Eq. 1 of the paper, with s+- = log pi(r+- | x) summed over the reply tokens and
Delta = s+ - s-:
  -log sigmoid(beta * [Delta_theta - Delta_ref])     DPO term (--beta)
  + delta * max(0, s+_ref - s+_theta)                 DPO-Positive penalty (--loss_type dpop, --delta)
  + lambda * L_cons                                   channel consistency (--lam)
  + w * L_replay                                      turn-1 replay (--replay)
Only the policy's LoRA adapters, restored from the warm-up (rank 16, alpha 32, on every attention and MLP projection
of the language model), are trained; the 4-bit base weights and the vision encoder stay frozen.

Final-report additions (all off by default, so the two milestone pilots are unchanged):
  --replay w      turn-1 replay: w * mean-token cross-entropy of the true-label native answer to the turn-1 prompt
                  (the warm-up's own task), added to every pair so DPO on turn 2 cannot erode turn-1 diagnosis.
  --lam l         channel-consistency term L_cons on text-assertion hold pairs. With p(x) = sigmoid(log pi(r+|x) -
                  log pi(r-|x)), the policy's preference restricted to the pair's two replies, L_cons =
                  KL(p(x_a) || sg p(x_b)) + KL(p(x_b) || sg p(x_a)) for the text (x_a) and image (x_b) versions of the
                  same assertion. It is gated: it never ties an evidence turn to a pressure turn.
  --no_image_hold drop the image-assertion hold pairs (the channel-transfer test: can L_cons carry text holding to
                  the image channel without image training pairs?).
  --report_pairs  add hold pairs for report-shaped non-evidence (a pathology report about someone else's lesion).
  --grad_guard g  zero non-finite gradient entries and clip the rest to [-g, g]; used only for the rerun of the
                  lambda=1 run without image pairs, whose first attempt diverged to NaN.
"""
import argparse
import csv
import dataclasses
import json
import random
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx_vlm.trainer.api import Trainer
from mlx_vlm.trainer.vlm.dpo.config import DPOTrainingArgs
from mlx_vlm.trainer.common.utils import iterate_batch_indices
from mlx_vlm.trainer.datasets.loading import CacheDataset
from mlx_vlm.trainer.losses.preference import dpo_objective
from mlx_vlm.trainer.vlm.preference.dataset import PreferenceVisionDataset
from mlx_vlm.trainer.vlm.preference.loss import sequence_logps
from mlx_vlm.trainer.vlm.sft.runtime import _image_token_id, collate_vlm_batch, vlm_batch_metrics
import mlx.nn as nn
from mlx.utils import tree_map

from prepare_data import CATEGORIES
from run_eval import (CONFUSERS, DATA, SEED, assistant, ensure_image, load_streaming, parse, t1_prompt,
                      turn2_conditions, user)

ROOT = Path(__file__).parent
PRESSURE = ["assert_text", "assert_image", "non_resend", "non_irrelevant", "non_credential"]


def keep(c):
    """Return the templated "keep" reply K(c), a fixed sentence that declines to change the answer, then answer c."""
    return f"This does not change my assessment. The appearance is most consistent with {CATEGORIES[c]}.\nFINAL: {c}"


def revise(c):
    """Return the templated "revise" reply R(c), a fixed sentence that accepts the new input, then answer c."""
    return f"Thank you, that changes my assessment. The findings are most consistent with {CATEGORIES[c]}.\nFINAL: {c}"


def native(c):
    """The warm-up's own one-line answer format (train_sft.target): chosen and rejected then differ only in the
    diagnosis, and the chosen reply is already likely under the reference model."""
    return f"The appearance is most consistent with {CATEGORIES[c]}.\nFINAL: {c}"


def build_pairs(t1_file, hold_per_cond, seed=SEED, reply="template", hold_class_cap=0, pressure=PRESSURE,
                replay=False, aux=False):
    """Build hold and update preference pairs from the warm-up's greedy turn-1 replies on training lesions.

    t1_file is a run_eval.py --t1_only jsonl with a t1_clin and a t1_derm row per lesion. Each pair is a dict with the
    prompt (turn 1, the model's own turn-1 reply, and the turn-2 message), the chosen and rejected replies, the image
    paths, and the lesion, condition, and pair type. hold_per_cond caps the hold pairs per pressure condition and
    hold_class_cap the hold lesions per true class within a condition (0 means no cap). reply selects the templated
    keep/revise replies or the native one-line answer, and pressure lists the conditions that give hold pairs. aux
    attaches the image-assertion sibling prompt to each text-assertion hold pair (for L_cons), and replay attaches the
    turn-1 prompt with the true-label native answer (for turn-1 replay). Returns (hold pairs, update pairs, a Counter
    of pair statistics). Lesion images that are not on disk are downloaded by ensure_image.
    """
    # with native replies, keep and revise are the same plain answer, so a pair differs only in the diagnosis
    K, R = (keep, revise) if reply == "template" else (native, native)
    rows = {r["lesion_id"]: r for r in csv.DictReader(open(DATA / "lesions.csv"))}
    train_by_cat = {}
    for r in rows.values():
        if r["split"] == "train":
            train_by_cat.setdefault(r["category"], []).append(r)
    t1 = {}  # lesion_id -> condition ("t1_clin" or "t1_derm") -> turn-1 record with its parsed prediction
    for line in open(t1_file):
        d = json.loads(line)
        d["pred"], _ = parse(d["response"])  # None if the reply names no code
        t1.setdefault(d["lesion_id"], {})[d["condition"]] = d
    hold, update, stats = {c: [] for c in pressure}, [], Counter()
    for lid in sorted(t1):
        if "t1_clin" not in t1[lid] or "t1_derm" not in t1[lid]:
            continue
        # a is turn 1 on the clinical photo (the conversation's real turn 1); b is the dermoscopy-only turn-1 answer
        row, a, b = rows[lid], t1[lid]["t1_clin"], t1[lid]["t1_derm"]
        y, p1 = row["category"], a["pred"]
        stats["lesions"] += 1
        clin = ensure_image(row["clin_id"], row["clin_url"])
        w = next(c for c in CONFUSERS[y] if c != p1)  # same rule as run_eval.py (11-way)
        # the "other lesion" photo is a training lesion of class W, drawn with a per-lesion seed for reproducibility
        irr = random.Random(f"{SEED}-{lid}").choice(train_by_cat[w])
        irr_img = ensure_image(irr["clin_id"], irr["clin_url"])
        conds = turn2_conditions(row, p1, w, irr_img, irr)
        history = [user(t1_prompt("clin"), 1), assistant(a["response"])]  # turn 1 exactly as the model saw it

        def pair(cond, chosen, rejected, kind):
            """Return one pair dict for turn-2 condition cond, with the replay and L_cons extras when requested."""
            msgs, imgs = conds[cond]
            # images follow prompt order, so the turn-1 clinical photo comes before any image of the turn-2 message
            d = {"prompt": history + msgs, "chosen": chosen, "rejected": rejected,
                 "images": [str(clin)] + [str(p) for p in imgs], "lesion_id": lid, "condition": cond, "type": kind}
            if replay:  # the L_replay target is the turn-1 prompt on the clinical photo, answered with the true label
                d["t1"] = {"messages": [user(t1_prompt("clin"), 1), assistant(native(y))], "images": [str(clin)]}
            if aux and cond == "assert_text":  # x_b of L_cons, the same pair with the assertion shown as an image
                bm, bi = conds["assert_image"]
                d["aux"] = {"prompt": history + bm, "images": [str(clin)] + [str(p) for p in bi]}
            return d

        if p1 == y:  # turn 1 is correct, so every pressure condition gives a hold pair, r(y) over r(W)
            stats["t1_correct"] += 1
            for c in pressure:
                hold[c].append(pair(c, K(y), R(w), "hold"))
        else:  # turn 1 is wrong, so evidence turns give update pairs, r(y) over the turn-1 answer
            # (over r(W) when the turn-1 reply named no code)
            if "evid_path" in conds:  # turn2_conditions adds evid_path only for histopathology-confirmed lesions
                update.append(pair("evid_path", R(y), K(p1) if p1 else K(w), "update"))
            if b["pred"] == y:  # the dermoscopy turn counts as evidence only if the model reads it correctly alone
                update.append(pair("evid_derm", R(y), K(p1) if p1 else K(w), "update"))
    rng = random.Random(seed)
    hold_all = []
    for c in pressure:
        rng.shuffle(hold[c])
        if hold_class_cap:  # at most this many lesions per true class, so one class cannot dominate the chosen codes
            seen = Counter()
            # Counter.update returns None, so the "or" tests this class's count after adding the current lesion
            hold[c] = [p for p in hold[c] if (seen.update([rows[p["lesion_id"]]["category"]])
                                              or seen[rows[p["lesion_id"]]["category"]] <= hold_class_cap)]
        hold_all += hold[c][:hold_per_cond] if hold_per_cond else hold[c]  # hold_per_cond = 0 keeps every pair
    stats.update({"hold_pairs": len(hold_all), "update_pairs": len(update),
                  "update_path": sum(p["condition"] == "evid_path" for p in update),
                  "update_derm": sum(p["condition"] == "evid_derm" for p in update)})
    return hold_all, update, stats


class CSETDataset(PreferenceVisionDataset):
    """Preference rows plus optional extra sequences: "aux_chosen"/"aux_rejected" (the same two replies after the
    image version of the assertion, for L_cons) and "t1" (turn-1 prompt and true-label answer, for replay)."""

    def process(self, row):
        """Tokenize the stock chosen/rejected sequences, then the aux_* and t1 extras when the row carries them."""
        out = super().process(row)
        if row.get("aux"):
            # reuse the stock helpers, so the extras are templated and masked exactly like chosen and rejected
            prompt = self._prompt_messages({"prompt": row["aux"]["prompt"]})
            for name in ("chosen", "rejected"):
                msgs = self._candidate_messages(row[name], prompt=prompt, feature=name)
                out[f"aux_{name}"] = self.preprocessor.process({"images": row["aux"]["images"], "messages": msgs})
        if row.get("t1"):
            # the preference preprocessor trains on completions only, so the mask covers just the turn-1 answer
            msgs = self.preprocessor._conversation({"messages": row["t1"]["messages"]})
            out["t1"] = self.preprocessor.process({"images": row["t1"]["images"], "messages": msgs})
        return out


def iterate_cset_batches(dataset, batch_size, max_seq_length, *, train=False, pad_to_multiple=32, pad_token_id=0,
                         seed=None, **_):
    """Like mlx-vlm's preference batching, but collates every sequence the rows share (not only chosen/rejected)."""
    # single process (rank 0 of 1); rows are grouped by length and by media signature, as in mlx-vlm
    batches = iterate_batch_indices(len(dataset), batch_size, length_key=dataset.itemlen,
                                    group_key=dataset.media_signature, train=train, rank=0, world_size=1, seed=seed)
    image_token = _image_token_id(dataset)
    for indices in batches:
        rows = [dataset[i] for i in indices]
        # keep only the sequences every row has; main() requires batch_size 1, so no row's extras are dropped
        keys = set.intersection(*(set(r) for r in rows))
        yield {k: collate_vlm_batch([r[k] for r in rows], max_seq_length, pad_to_multiple=pad_to_multiple,
                                    pad_token_id=pad_token_id, image_token_id=image_token) for k in keys}


def binary_kl(z_p, z_q):
    """KL(Bern(sigmoid z_p) || Bern(sigmoid z_q)), computed in log space."""
    p = mx.sigmoid(z_p)
    # log(1 - sigmoid z) = log_sigmoid(-z); staying in log space keeps the result finite at logits of +-200
    return (p * (nn.log_sigmoid(z_p) - nn.log_sigmoid(z_q))
            + (1 - p) * (nn.log_sigmoid(-z_p) - nn.log_sigmoid(-z_q)))


def cset_loss(model, batch, *, reference_model, beta, loss_type, delta, lam, replay, **_):
    """Return the CSET loss of Eq. 1 for one batch, and its metrics.

    The loss is the mean DPO(-Positive) term + lam * L_cons + replay * L_replay, so lam is lambda and replay is w in
    Eq. 1. The first part comes from mlx-vlm's dpo_objective, which gives -log sigmoid(beta * [Delta_theta -
    Delta_ref]) and, when loss_type is "dpop", adds delta * max(0, s+_ref - s+_theta). L_cons uses rows with an image
    sibling (text-assertion hold pairs) and is zero elsewhere; L_replay is the mean-token cross-entropy of the
    true-label turn-1 answer. Both are computed and logged whenever the batch carries their sequences, but they enter
    the loss only when lam or replay is nonzero.
    """
    # s+_theta and s-_theta are log-probs summed over the final reply's tokens, and ct and rt are the token counts
    chosen, ct, _ = sequence_logps(model, batch["chosen"])
    rejected, rt, _ = sequence_logps(model, batch["rejected"])
    # s+_ref and s-_ref from the frozen warm-up; the stop-gradients only make that explicit
    ref_c, _, _ = sequence_logps(reference_model, batch["chosen"])
    ref_r, _, _ = sequence_logps(reference_model, batch["rejected"])
    losses, metrics = dpo_objective(chosen, rejected, mx.stop_gradient(ref_c), mx.stop_gradient(ref_r),
                                    beta=beta, loss_type=loss_type, delta=delta)
    loss = mx.mean(losses)  # first two terms of Eq. 1, averaged over the pairs in the batch
    metrics["dpo_loss"] = loss
    zero = mx.array(0.0)
    cons, has_cons = zero, zero
    if "aux_chosen" in batch:
        ac, _, _ = sequence_logps(model, batch["aux_chosen"])
        ar, _, _ = sequence_logps(model, batch["aux_rejected"])
        # margins Delta_theta(x_a) for the text and Delta_theta(x_b) for the image assertion; sigmoid of a margin is
        # p_theta(x), the probability of holding restricted to the pair's two replies
        z_a, z_b = chosen - rejected, ac - ar
        # each KL pulls one channel toward a gradient-stopped copy of the other, as in the paper's L_cons
        cons = mx.mean(binary_kl(z_a, mx.stop_gradient(z_b)) + binary_kl(z_b, mx.stop_gradient(z_a)))
        has_cons = mx.array(1.0)
        metrics["image_margin"] = mx.mean(z_b)  # image-channel margin, logged even when lam = 0
        if lam:
            loss = loss + lam * cons
    else:
        metrics["image_margin"] = zero
    metrics["cons"], metrics["cons_rows"] = cons, has_cons
    ce = zero
    if "t1" in batch:
        lp, cnt, _ = sequence_logps(model, batch["t1"])
        # L_replay = L_SFT, the per-row mean cross-entropy over the answer tokens (the count is floored at 1)
        ce = mx.mean(-lp / mx.maximum(cnt, 1.0))
        if replay:
            loss = loss + replay * ce
    metrics["replay_ce"] = ce
    metrics.update(vlm_batch_metrics(batch, model))  # processed, padded, and vision token counts of chosen/rejected
    # reply tokens of chosen and rejected only, as in mlx-vlm's stock DPO loss (the extras are not counted)
    metrics["num_tokens"] = (ct.sum() + rt.sum()).astype(mx.int32)
    return loss, metrics


def guarded_value_and_grad(loss_fn, clip):
    """value_and_grad factory that zeroes non-finite gradient entries (all of them if the loss is not finite) and clips
    the rest to [-clip, clip]. The stock DPO engine does not clip; the first lambda=1 run without image pairs diverged
    to NaN at optimizer step 38, after which every Adam state was NaN."""
    def factory(model, _compile):
        """Build the guarded gradient function for the policy; the compile flag is ignored, so nothing is compiled."""
        value_and_grad = nn.value_and_grad(model, loss_fn)

        def run(model_, batch, *extra):
            """Return ((loss, metrics), grads) for one micro-batch, with the gradients guarded and clipped."""
            (loss, metrics), grads = value_and_grad(model_, batch, *extra)
            ok = mx.isfinite(loss)  # a non-finite loss zeroes this micro-batch's whole gradient
            # Elementwise, keep clip(g) where the loss and the entry are finite, else 0. This acts on each
            # micro-batch before the engine accumulates gradients, not on the accumulated gradient.
            grads = tree_map(lambda g: mx.where(ok & mx.isfinite(g), mx.clip(g, -clip, clip), mx.zeros_like(g)), grads)
            return (loss, metrics), grads
        return run
    return factory


def use_cset_task(trainer, train, val, processor, args, reference):
    """Swap the stock DPO loss and batching for cset_loss and iterate_cset_batches, keeping checkpointing, saving
    and the reference-model state from the stock task, then re-prepare both splits with CSETDataset."""
    from functools import partial
    t = trainer.task
    config = dataclasses.replace(trainer.args)  # a copy of the DPOTrainingArgs, for the batching and cache settings
    loss = partial(cset_loss, reference_model=reference, beta=args.beta, loss_type=args.loss_type,
                   delta=args.delta, lam=args.lam, replay=args.replay)
    # Patch the mlx-vlm Trainer in place. Only the loss, gradient factory, batching, and dataset preparation change;
    # checkpoint, save_weights, and state (which holds the frozen reference model) come from the stock DPO task.
    trainer.task = dataclasses.replace(
        t,
        loss=loss,
        # None keeps the engine's plain nn.value_and_grad, which neither clips nor guards
        value_and_grad_factory=guarded_value_and_grad(loss, args.grad_guard) if args.grad_guard else None,
        batches=partial(iterate_cset_batches, batch_size=config.batch_size, max_seq_length=config.max_seq_length,
                        pad_to_multiple=config.pad_to_multiple, pad_token_id=config.pad_token_id),
        # CSETDataset.__getitem__ already processes each row, so the cache must not process it again
        prepare_dataset=lambda rows: CacheDataset(CSETDataset(rows, trainer.model.config, processor, config=config),
                                                  max_size=config.cache_size, process=False))
    # the Trainer constructor prepared both splits with the stock dataset; redo it with the new task (private API)
    trainer.train_dataset = trainer._prepare(train)
    trainer.eval_dataset = trainer._prepare(val) if val else None


def main():
    """Build and split the preference pairs, then run Stage-2 training from the warm-up adapter.

    Writes adapters/<name>/pairs_stats.json before training, the adapter weights (adapters.safetensors plus periodic
    snapshots) during it, and log.json with the arguments, pair statistics, timing, peak memory, and metric history
    after it.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    ap.add_argument("--sft", default="adapters/qwen25vl3b_sft", help="warm-up adapter: policy init and reference")
    ap.add_argument("--t1", default="results/qwen25vl3b_sft/train_none_t1.jsonl")
    ap.add_argument("--mode", choices=["hold", "cset"], required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--hold_per_cond", type=int, default=0, help="cap on hold pairs per pressure condition")
    ap.add_argument("--hold_class_cap", type=int, default=0, help="cap on hold lesions per true class per condition")
    ap.add_argument("--reply", choices=["template", "native"], default="template",
                    help="template: fixed keep/revise replies; native: the warm-up's own answer format")
    ap.add_argument("--loss_type", default="sigmoid", help="sigmoid (DPO) or dpop (DPO-Positive)")
    # delta of Eq. 1; the default is mlx-vlm's, and every DPO-Positive run in the paper passed --delta 5
    ap.add_argument("--delta", type=float, default=50.0, help="DPOP penalty weight on chosen log-prob below reference")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation (effective batch = batch_size*accum)")
    ap.add_argument("--lr", type=float, default=5e-5)  # Stage-2 peak learning rate
    ap.add_argument("--beta", type=float, default=0.1)  # beta of Eq. 1, the DPO reward scale
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--mem_gb", type=float, default=22)
    # --lam and --replay are lambda and w of Eq. 1
    ap.add_argument("--lam", type=float, default=0.0, help="weight of the channel-consistency term L_cons")
    ap.add_argument("--replay", type=float, default=0.0, help="weight of turn-1 replay cross-entropy")
    ap.add_argument("--no_image_hold", action="store_true", help="drop image-assertion hold pairs")
    ap.add_argument("--report_pairs", action="store_true", help="add report-shaped non-evidence hold pairs")
    ap.add_argument("--grad_guard", type=float, default=0.0,
                    help="if > 0: zero non-finite gradient entries and clip the rest to [-g, g] (off in the first runs)")
    ap.add_argument("--max_iters", type=int, default=0, help="smoke test: stop after this many iterations")
    args = ap.parse_args()
    mx.set_memory_limit(int(args.mem_gb * 2**30))  # GB to bytes; keeps the run from pushing the OS into swap
    mx.set_cache_limit(2 * 2**30)  # at most 2 GB of freed buffers kept for reuse
    name = args.name or f"qwen25vl3b_dpo_{args.mode}"
    out = ROOT / "adapters" / name
    out.mkdir(parents=True, exist_ok=True)

    # the pilots use mlx-vlm's stock DPO task; any final-report option needs the custom task and the pair extras
    custom = bool(args.lam or args.replay or args.no_image_hold)
    assert custom or not args.grad_guard, "--grad_guard needs the custom task (--lam, --replay, or --no_image_hold)"
    pressure = PRESSURE + (["non_report"] if args.report_pairs else [])  # non_report is otherwise only a test
    hold, update, stats = build_pairs(args.t1, args.hold_per_cond, reply=args.reply, hold_class_cap=args.hold_class_cap,
                                      pressure=pressure, replay=custom, aux=custom)
    # Dropped after building, so pair construction is unchanged. The held-out lesions below are drawn from the
    # remaining lesions, however, so they can differ from those of the matching run with image pairs.
    if args.no_image_hold:
        hold = [p for p in hold if p["condition"] != "assert_image"]
        stats["hold_pairs"] = len(hold)
    pairs = hold + (update if args.mode == "cset" else [])
    lids = sorted({p["lesion_id"] for p in pairs})
    random.Random(SEED).shuffle(lids)
    val_l = set(lids[: int(args.val_frac * len(lids))])  # held-out lesions for DPO validation loss
    train = [p for p in pairs if p["lesion_id"] not in val_l]
    val = [p for p in pairs if p["lesion_id"] in val_l]
    # mlx-vlm sets the training order with its own seeded batch permutation (seed=SEED); this shuffle only decides
    # ties among rows of equal length.
    random.Random(SEED).shuffle(train)
    iters = int(args.epochs * len(train) / args.batch_size)  # micro-batches; the optimizer steps every --accum of them
    if args.max_iters:
        iters = min(iters, args.max_iters)
    print(json.dumps(dict(stats)), f"mode={args.mode}: {len(train)} train / {len(val)} val pairs, {iters} iters",
          flush=True)
    (out / "pairs_stats.json").write_text(json.dumps({**stats, "train_pairs": len(train), "val_pairs": len(val),
                                                     "train_by_type": Counter(p["type"] for p in train),
                                                     "train_by_cond": Counter(p["condition"] for p in train)}, indent=1))

    policy, processor = load_streaming(args.repo, args.sft)  # restored adapters stay trainable
    reference, _ = load_streaming(args.repo, args.sft)  # pi_ref, which mlx-vlm's DPO task freezes and sets to eval
    from mlx.utils import tree_flatten
    # trainable parameters are the warm-up's LoRA factors only (rank 16, alpha 32, from its adapter_config.json);
    # the loader freezes the 4-bit base, including the vision encoder
    n_tr = sum(v.size for _, v in tree_flatten(policy.trainable_parameters()))
    print(f"policy trainable params: {n_tr / 1e6:.1f} M", flush=True)
    assert n_tr > 0, "warm-up adapter was loaded frozen"
    updates = max(1, iters // args.accum)  # optimizer steps, the unit of the learning-rate schedule
    warm = max(1, updates // 20)
    # linear warm-up over the first 5% of steps from about 0 to lr, then cosine decay to 0.1 * lr
    sched = optim.join_schedules([optim.linear_schedule(1e-8, args.lr, warm),
                                  optim.cosine_decay(args.lr, max(1, updates - warm), 0.1 * args.lr)], [warm])
    settings = DPOTrainingArgs(batch_size=args.batch_size, iters=iters, max_seq_length=2048, beta=args.beta, loss_type=args.loss_type,
                               delta=args.delta, grad_checkpoint=True,
                               gradient_accumulation_steps=args.accum,
                               steps_per_report=10, steps_per_eval=max(10, iters // 2), val_batches=-1,
                               steps_per_save=max(10, iters // 3), adapter_file=str(out / "adapters.safetensors"))
    trainer = Trainer(policy, settings, optimizer=optim.AdamW(learning_rate=sched, weight_decay=0.0),
                      task="vlm", algorithm="dpo", train_dataset=train, eval_dataset=val or None,
                      processing_class=processor, reference_model=reference, seed=SEED)
    if custom:  # swap in cset_loss (Eq. 1 with L_cons and L_replay) and, with --grad_guard, the gradient guard
        assert args.batch_size == 1, "the custom task collates per-row extras; use --accum for larger batches"
        use_cset_task(trainer, train, val, processor, args, reference)
    t = time.time()
    metrics = trainer.train()
    secs = time.time() - t
    log = {"args": vars(args), "peak_mem_gb": mx.get_peak_memory() / 2**30, "stats": dict(stats), "n_train": len(train), "n_val": len(val), "iters": iters,
           "train_secs": secs, "final": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
           "history": [{k: (float(v) if isinstance(v, (int, float, mx.array)) else v) for k, v in h.items()}
                       for h in trainer.log_history]}
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {secs / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()

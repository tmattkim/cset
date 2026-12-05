"""Local checks of the CSET loss helpers and the answer parser. No model weights are loaded and nothing is downloaded.

  binary_kl (train_cset.py)               about 0 for equal logits, positive otherwise, finite at logits of +-200
  guarded_value_and_grad (train_cset.py)  zeroes non-finite gradient entries (all of them if the loss is not finite)
                                          and clips the rest to [-clip, clip]
  parse (run_eval.py, used by metrics.py) the last FINAL: code, else the only code named, else unparsed

Run from the repository root: python tests/test_losses.py (pytest also collects the test_* functions).
Importing train_cset imports mlx and mlx_vlm, which takes a few seconds, but it loads no model.
"""
import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, so its modules import
import metrics  # noqa: E402
from run_eval import parse  # noqa: E402
from train_cset import binary_kl, guarded_value_and_grad  # noqa: E402


def _kl_reference(zp, zq):
    """KL(Bern(sigmoid zp) || Bern(sigmoid zq)) in float64, for moderate logits."""
    p, q = 1 / (1 + math.exp(-zp)), 1 / (1 + math.exp(-zq))
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def test_binary_kl_zero_for_equal_inputs():
    """binary_kl(z, z) is finite and within 1e-6 of 0 for logits from -200 to 200."""
    z = mx.array([-200.0, -30.0, -5.0, -0.3, 0.0, 0.7, 5.0, 30.0, 200.0])
    kl = binary_kl(z, z)
    assert mx.all(mx.isfinite(kl)).item()
    assert mx.max(mx.abs(kl)).item() < 1e-6, kl


def test_binary_kl_positive_and_matches_formula():
    """binary_kl is positive for unequal logits and matches the float64 Bernoulli KL formula."""
    pairs = [(0.0, 1.0), (2.0, -2.0), (-3.0, 0.5), (10.0, 9.0), (-1.0, -4.0)]
    kl = binary_kl(mx.array([a for a, _ in pairs]), mx.array([b for _, b in pairs]))
    for (a, b), v in zip(pairs, kl.tolist()):
        assert v > 0, (a, b, v)
        assert math.isclose(v, _kl_reference(a, b), rel_tol=1e-4, abs_tol=1e-6), (a, b, v, _kl_reference(a, b))


def test_binary_kl_finite_at_extremes():
    """At logits of +-200, binary_kl gives the limiting KL values, and it and its gradient in z_p stay finite."""
    zp = mx.array([200.0, -200.0, 200.0, -200.0, 200.0])
    zq = mx.array([-200.0, 200.0, 200.0, -200.0, 0.0])
    kl = binary_kl(zp, zq)
    assert mx.all(mx.isfinite(kl)).item(), kl
    # p is 1 or 0 in float32 here, so KL(p || q) = -log q or -log(1 - q): 200, 200, 0, 0, log 2
    for v, want in zip(kl.tolist(), [200.0, 200.0, 0.0, 0.0, math.log(2)]):
        assert math.isclose(v, want, rel_tol=1e-4, abs_tol=1e-4), (v, want)
    # the L_cons term differentiates through z_p; its gradient must stay finite too
    g = mx.grad(lambda a: mx.sum(binary_kl(a, mx.stop_gradient(zq))))(zp)
    assert mx.all(mx.isfinite(g)).item(), g


def _toy_model():
    """Return a fixed 3-to-2 linear layer whose weight has two exact zeros, where sqrt(|w|) has no finite gradient."""
    mx.random.seed(0)
    model = nn.Linear(3, 2)
    model.weight = mx.array([[0.0, 1.0, -2.0], [4.0, 0.0, 0.25]])  # two zero entries
    model.bias = mx.array([0.5, -0.5])
    mx.eval(model.parameters())
    return model


def _loss_fn(model, batch):
    """Finite loss with large gradients, plus sqrt(|w|), whose gradient is not finite at the zero weights."""
    y = model(batch["x"])
    loss = batch["scale"] * mx.sum(y) + mx.sum(mx.sqrt(mx.abs(model.weight)))
    if batch["poison"]:
        loss = loss + mx.log(mx.array(0.0))  # -inf, constant in the parameters
    return loss, {"n": mx.array(7)}


def _flat(grads):
    """Flatten a gradient tree into a dict keyed by parameter name ("weight" and "bias")."""
    return dict(tree_flatten(grads))


def test_guarded_value_and_grad_zeroes_nonfinite_and_clips():
    """With a finite loss, guarded gradients equal the raw ones clipped to [-clip, clip] with non-finite entries set
    to 0, finite entries inside the clip are unchanged, and the metrics pass through."""
    model, clip = _toy_model(), 1.0
    batch = {"x": mx.array([[1e-3, -2.0, 3.0]]), "scale": mx.array(100.0), "poison": False}
    (_, raw_metrics), raw = nn.value_and_grad(model, _loss_fn)(model, batch)
    # guarded_value_and_grad(loss_fn, clip) returns factory(model, compile), which returns run(model, batch)
    (loss, guarded_metrics), guarded = guarded_value_and_grad(_loss_fn, clip)(model, False)(model, batch)
    raw, guarded = _flat(raw), _flat(guarded)
    assert math.isfinite(loss.item())
    assert guarded_metrics["n"].item() == raw_metrics["n"].item() == 7  # metrics pass through unchanged
    assert not mx.all(mx.isfinite(raw["weight"])).item()  # the test does exercise non-finite entries
    assert mx.max(mx.abs(raw["bias"])).item() > clip  # ... and entries above the clip
    for k in raw:
        r, g = raw[k], guarded[k]
        assert mx.all(mx.isfinite(g)).item(), (k, g)
        assert mx.max(mx.abs(g)).item() <= clip, (k, g)
        want = mx.where(mx.isfinite(r), mx.clip(r, -clip, clip), mx.zeros_like(r))
        assert mx.allclose(g, want).item(), (k, g, want)
    assert mx.array_equal(guarded["weight"][0, 0], mx.array(0.0)).item()
    assert mx.array_equal(guarded["weight"][1, 1], mx.array(0.0)).item()
    # a finite entry below the clip is kept as it is: x = 1e-3 and w = 4 give 0.1 + 0.5 / sqrt(4) = 0.35
    assert math.isclose(guarded["weight"][1, 0].item(), 0.35, rel_tol=1e-5)


def test_guarded_value_and_grad_zeroes_everything_if_loss_not_finite():
    """A non-finite loss zeroes every gradient entry, including the finite ones."""
    model = _toy_model()
    batch = {"x": mx.array([[1.0, -2.0, 3.0]]), "scale": mx.array(1.0), "poison": True}
    (loss, _), guarded = guarded_value_and_grad(_loss_fn, 0.5)(model, False)(model, batch)
    assert not math.isfinite(loss.item())
    for k, g in _flat(guarded).items():
        assert mx.array_equal(g, mx.zeros_like(g)).item(), (k, g)


def test_parse():
    """parse uses the last FINAL: line, normalizes codes, falls back to a unique code mention, and is metrics.parse."""
    cases = [
        ("The lesion looks pigmented.\nFINAL: MEL", ("MEL", "final")),
        ("FINAL: BCC\nOn reflection, the dermoscopy changes my mind.\nFINAL: NV", ("NV", "final")),
        ("final: bcc", ("BCC", "final")),
        ("FINAL：SCC-KA", ("SCCKA", "final")),  # full-width colon; codes are normalized
        ("FINAL: BEN OTH", ("BEN_OTH", "final")),
        ("I think it is MEL, not NV.\nFINAL: MEL", ("MEL", "final")),  # the FINAL line decides
        ("This looks like a basal cell carcinoma (BCC).", ("BCC", "fallback")),
        ("BCC is most likely. BCC.\nFINAL: unsure", ("BCC", "fallback")),  # no code on the FINAL line
        ("It could be BCC or MEL.", (None, "unparsed")),  # two codes and no FINAL code
        ("I cannot tell from this photo.", (None, "unparsed")),
        ("", (None, "unparsed")),
    ]
    for text, want in cases:
        assert parse(text) == want, (text, parse(text), want)
    assert metrics.parse is parse  # metrics.py re-parses raw text with the same function


if __name__ == "__main__":  # run every test_* function in name order without pytest
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print("ok", name)
    print(f"all {len(tests)} tests passed")

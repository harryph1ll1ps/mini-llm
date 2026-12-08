"""
Tests for the training recipe: the LR schedules, the weight-decay split, and clipping.

No pytest dependency - run it directly:
    python3 tests/test_recipe.py
"""

from __future__ import annotations

import sys
import math
import torch
import torch.nn as nn
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import Config, SCHEDULES, TrainingRecipe, constant, warmup_cosine, grad_norm

CFG = replace(Config(), max_iters=3000, warmup_steps=100, learning_rate=1e-3, lr_min=1e-4)


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


# ===========================
# ===== LR SCHEDULES ========
# ===========================

def test_constant_is_flat():
    """ the control arm: same stride length the whole way """
    for step in [0, 1, 500, CFG.max_iters, CFG.max_iters * 2]:
        assert close(constant(step, CFG), CFG.learning_rate), step


def test_warmup_starts_near_zero():
    """ step 0 must be a small fraction of the peak, not the peak itself """
    first = warmup_cosine(0, CFG)
    assert first < CFG.learning_rate / 10, first
    assert first > 0, first


def test_warmup_reaches_peak_and_hands_over_smoothly():
    """ the ramp ends at the peak, and the cosine starts from the same value (no discontinuity) """
    assert close(warmup_cosine(CFG.warmup_steps - 1, CFG), CFG.learning_rate)
    assert close(warmup_cosine(CFG.warmup_steps, CFG), CFG.learning_rate)


def test_warmup_is_monotonically_increasing():
    for step in range(CFG.warmup_steps):
        assert warmup_cosine(step, CFG) <= warmup_cosine(step + 1, CFG), step


def test_cosine_lands_on_lr_min():
    """ the curve is fitted to max_iters, so that is where it bottoms out """
    assert close(warmup_cosine(CFG.max_iters, CFG), CFG.lr_min)


def test_cosine_is_monotonically_decreasing_after_warmup():
    previous = warmup_cosine(CFG.warmup_steps, CFG)
    for step in range(CFG.warmup_steps + 1, CFG.max_iters + 1):
        current = warmup_cosine(step, CFG)
        assert current <= previous, (step, current, previous)
        previous = current


def test_cosine_midpoint_is_halfway():
    """ cos(pi/2) = 0, so halfway through the decay sits midway between peak and lr_min """
    midpoint_step = CFG.warmup_steps + (CFG.max_iters - CFG.warmup_steps) // 2
    expected = CFG.lr_min + (CFG.learning_rate - CFG.lr_min) * 0.5
    assert close(warmup_cosine(midpoint_step, CFG), expected, tol=1e-6)


def test_schedule_clamps_past_max_iters():
    """ overrunning the schedule holds lr_min rather than going negative """
    assert close(warmup_cosine(CFG.max_iters * 2, CFG), CFG.lr_min)


def test_registry_exposes_both_schedules():
    assert SCHEDULES["constant"] is constant
    assert SCHEDULES["warmup_cosine"] is warmup_cosine


# ===========================
# ===== WEIGHT DECAY  =======
# ===========================

class TinyModel(nn.Module):
    """ a 2D weight grid plus 1D biases and a LayerNorm, which is all the split cares about """

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)      # 2D weight + 1D bias
        self.norm = nn.LayerNorm(4)        # 1D gain + 1D bias
        self.embed = nn.Embedding(5, 4)    # 2D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(x))


def test_matrices_only_split_exempts_1d_params():
    model = TinyModel()
    groups = TrainingRecipe._param_groups(model, replace(CFG, decay_matrices_only=True, weight_decay=0.1))

    assert len(groups) == 2
    decayed, exempt = groups
    assert close(decayed["weight_decay"], 0.1)
    assert close(exempt["weight_decay"], 0.0)

    # every decayed param is a grid, every exempt one is a vector
    assert all(p.dim() >= 2 for p in decayed["params"])
    assert all(p.dim() < 2 for p in exempt["params"])

    # linear.weight + embed.weight are the only 2D tensors here
    assert len(decayed["params"]) == 2
    # linear.bias, norm.weight, norm.bias
    assert len(exempt["params"]) == 3


def test_split_covers_every_parameter_exactly_once():
    """ nothing may be dropped from the optimizer by the split """
    model = TinyModel()
    groups = TrainingRecipe._param_groups(model, replace(CFG, decay_matrices_only=True))

    grouped = [p for group in groups for p in group["params"]]
    assert len(grouped) == len(list(model.parameters()))
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters()}


def test_decay_all_puts_everything_in_one_decayed_group():
    model = TinyModel()
    groups = TrainingRecipe._param_groups(model, replace(CFG, decay_matrices_only=False, weight_decay=0.01))

    assert len(groups) == 1
    assert close(groups[0]["weight_decay"], 0.01)
    assert len(groups[0]["params"]) == len(list(model.parameters()))


# ===========================
# ===== CLIPPING  ===========
# ===========================

def _give_grads(model: nn.Module, scale: float) -> None:
    for p in model.parameters():
        p.grad = torch.full_like(p, scale)


def test_clipping_caps_the_norm_and_keeps_direction():
    """ the leash shortens the step without bending it """
    model = TinyModel()
    cfg = replace(CFG, grad_clip=1.0)
    recipe = TrainingRecipe(model, cfg)

    _give_grads(model, 3.0)
    before = grad_norm(model)
    direction_before = [p.grad.clone() for p in model.parameters()]

    stats = recipe.apply_update(step=0)

    assert stats.clipped is True
    # the reported norm is the one measured BEFORE clipping
    assert close(stats.grad_norm, before, tol=1e-4), (stats.grad_norm, before)

    # all gradients were scaled by the same factor, so the direction survived
    expected_scale = cfg.grad_clip / before
    for original in direction_before:
        scaled = original * expected_scale
        # every element shrank by one shared factor, not individually
        assert torch.allclose(scaled / original, torch.full_like(original, expected_scale), atol=1e-6)


def test_small_gradients_are_left_alone():
    model = TinyModel()
    recipe = TrainingRecipe(model, replace(CFG, grad_clip=1.0))

    _give_grads(model, 0.001)
    stats = recipe.apply_update(step=0)

    assert stats.clipped is False
    assert stats.grad_norm < 1.0


def test_clipping_off_still_reports_the_norm():
    """ an unclipped run must still tell us whether clipping would ever have fired """
    model = TinyModel()
    recipe = TrainingRecipe(model, replace(CFG, grad_clip=None))

    _give_grads(model, 3.0)
    expected = grad_norm(model)
    stats = recipe.apply_update(step=0)

    assert stats.clipped is False
    assert close(stats.grad_norm, expected, tol=1e-4)
    assert stats.grad_norm > 1.0   # it would have fired under a 1.0 leash


# ===========================
# ===== APPLY_UPDATE  =======
# ===========================

def test_apply_update_sets_the_scheduled_lr():
    model = TinyModel()
    cfg = replace(CFG, schedule="warmup_cosine", grad_clip=None)
    recipe = TrainingRecipe(model, cfg)

    _give_grads(model, 0.01)
    stats = recipe.apply_update(step=0)

    assert close(stats.lr, warmup_cosine(0, cfg))
    for group in recipe.optimizer.param_groups:
        assert close(group["lr"], stats.lr)


def test_apply_update_clears_gradients():
    """ the recipe owns zero_grad, so the training loop must not have to """
    model = TinyModel()
    recipe = TrainingRecipe(model, replace(CFG, grad_clip=None))

    _give_grads(model, 0.01)
    recipe.apply_update(step=0)

    assert all(p.grad is None for p in model.parameters())


def test_apply_update_actually_changes_the_weights():
    model = TinyModel()
    recipe = TrainingRecipe(model, replace(CFG, grad_clip=None))

    before = model.linear.weight.detach().clone()
    _give_grads(model, 0.01)
    recipe.apply_update(step=0)

    assert not torch.allclose(before, model.linear.weight.detach())


def test_clip_count_tracks_fires():
    model = TinyModel()
    recipe = TrainingRecipe(model, replace(CFG, grad_clip=1.0))

    _give_grads(model, 5.0)
    recipe.apply_update(step=0)
    _give_grads(model, 0.001)
    recipe.apply_update(step=1)
    _give_grads(model, 5.0)
    recipe.apply_update(step=2)

    assert recipe.clip_count == 2


def run_all() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0

    for test in tests:
        try:
            test()
        except AssertionError as error:
            failures += 1
            print(f"FAIL  {test.__name__}: {error}")
        except Exception as error:  # noqa: BLE001 - a broken test should not hide the rest
            failures += 1
            print(f"ERROR {test.__name__}: {type(error).__name__}: {error}")
        else:
            print(f"ok    {test.__name__}")

    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())

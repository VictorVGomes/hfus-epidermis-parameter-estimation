"""Unit tests for src/models/sam.py."""

import pytest
import torch
import torch.nn as nn

from src.models.sam import SAM


@pytest.fixture
def simple_model():
    torch.manual_seed(0)
    return nn.Linear(4, 2)


@pytest.fixture
def sam_sgd(simple_model):
    return SAM(
        simple_model.parameters(),
        torch.optim.SGD,
        rho=0.05,
        lr=0.01,
        momentum=0.9,
    )


@pytest.fixture
def sam_adamw(simple_model):
    return SAM(
        simple_model.parameters(),
        torch.optim.AdamW,
        rho=0.05,
        lr=1e-3,
        weight_decay=0.01,
    )


def _one_pass(model, optimizer, x):
    """Run a single forward-backward pass and return the loss."""
    loss = model(x).sum()
    loss.backward()
    return loss


class TestSAMInit:
    def test_param_groups_shared(self, simple_model, sam_adamw):
        """SAM.param_groups must be the same object as base_optimizer.param_groups."""
        assert sam_adamw.param_groups is sam_adamw.base_optimizer.param_groups

    def test_negative_rho_raises(self, simple_model):
        with pytest.raises(ValueError, match="rho"):
            SAM(simple_model.parameters(), torch.optim.SGD, rho=-0.1, lr=0.01)

    def test_base_optimizer_is_instantiated(self, sam_sgd):
        assert isinstance(sam_sgd.base_optimizer, torch.optim.SGD)

    def test_lr_propagates_to_base(self, sam_adamw):
        """Changing LR via SAM.param_groups should be visible in base_optimizer."""
        sam_adamw.param_groups[0]["lr"] = 9e-4
        assert sam_adamw.base_optimizer.param_groups[0]["lr"] == 9e-4


class TestSAMFirstStep:
    def test_perturbs_weights(self, simple_model, sam_sgd):
        x = torch.randn(3, 4)
        original = simple_model.weight.data.clone()
        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.first_step(zero_grad=False)
        assert not torch.allclose(simple_model.weight.data, original), (
            "first_step should perturb weights away from original"
        )

    def test_saves_old_p(self, simple_model, sam_sgd):
        x = torch.randn(3, 4)
        weight_before = simple_model.weight.data.clone()
        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.first_step(zero_grad=False)
        # old_p for the weight parameter should equal its pre-perturbation value
        weight_param = simple_model.weight
        assert torch.allclose(
            sam_sgd.state[weight_param]["old_p"], weight_before
        )

    def test_zero_grad_flag(self, simple_model, sam_sgd):
        x = torch.randn(3, 4)
        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.first_step(zero_grad=True)
        for group in sam_sgd.param_groups:
            for p in group["params"]:
                assert p.grad is None or p.grad.abs().max() == 0


class TestSAMSecondStep:
    def test_full_two_step_updates_weights(self, simple_model, sam_sgd):
        x = torch.randn(3, 4)
        before = simple_model.weight.data.clone()

        # Pass 1
        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.first_step(zero_grad=True)

        # Pass 2
        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.second_step(zero_grad=True)

        # Weights should have changed (actual gradient update applied)
        assert not torch.allclose(simple_model.weight.data, before)

    def test_second_step_restores_before_updating(self, simple_model, sam_sgd):
        """After second_step, weights must NOT equal perturbed weights."""
        x = torch.randn(3, 4)
        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.first_step(zero_grad=True)
        perturbed = simple_model.weight.data.clone()

        _one_pass(simple_model, sam_sgd, x)
        sam_sgd.second_step(zero_grad=True)

        # post-update ≠ perturbed (weights were restored then SGD-updated)
        assert not torch.allclose(simple_model.weight.data, perturbed)


class TestSAMStep:
    def test_step_raises(self, simple_model, sam_sgd):
        with pytest.raises(NotImplementedError):
            sam_sgd.step()


class TestAdaptiveSAM:
    def test_adaptive_first_step_does_not_raise(self, simple_model):
        opt = SAM(
            simple_model.parameters(),
            torch.optim.SGD,
            rho=0.05,
            adaptive=True,
            lr=0.01,
        )
        x = torch.randn(3, 4)
        _one_pass(simple_model, opt, x)
        opt.first_step(zero_grad=True)  # should not raise


class TestSAMWithAdamW:
    def test_two_step_with_adamw(self, simple_model, sam_adamw):
        x = torch.randn(3, 4)
        before = simple_model.weight.data.clone()

        _one_pass(simple_model, sam_adamw, x)
        sam_adamw.first_step(zero_grad=True)

        _one_pass(simple_model, sam_adamw, x)
        sam_adamw.second_step(zero_grad=True)

        assert not torch.allclose(simple_model.weight.data, before)

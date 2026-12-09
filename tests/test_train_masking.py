"""Tests for the DeBERTa consistency masking logic (no model downloads)."""

import pytest
import torch

from models.train_deberta import (
    REV_PERM,
    assert_consistency_mask,
    compute_consistency_loss,
)


class TinyModel(torch.nn.Module):
    """Small mock model so the test never downloads a transformer."""

    def __init__(self, input_dim: int = 3, num_labels: int = 4):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)


def test_rev_perm_applied_twice_is_identity():
    permutation = torch.tensor(REV_PERM, dtype=torch.long)
    assert torch.equal(
        permutation[permutation], torch.arange(len(REV_PERM), dtype=torch.long)
    )


def test_consistency_is_zero_without_reverse_pairs():
    torch.manual_seed(0)
    model = TinyModel()
    features = torch.randn(5, 3)
    logits = model(features)

    empty_pairs = torch.empty((0, 2), dtype=torch.long)
    loss = compute_consistency_loss(logits, empty_pairs, REV_PERM)
    assert loss.item() == 0.0


def test_consistency_is_zero_for_matching_reversed_distributions():
    # EQUIVALENCE reverses to itself, so identical logits give zero distance.
    logits = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
        ]
    )
    pair_indices = torch.tensor([[0, 1]], dtype=torch.long)
    loss = compute_consistency_loss(logits, pair_indices, REV_PERM)
    assert loss.item() == pytest.approx(0.0)


def test_consistency_is_positive_for_inconsistent_pair():
    # p(x) = FORWARD, p(x_rev) = FORWARD; the reverse should be BACKWARD.
    logits = torch.tensor(
        [
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
        ]
    )
    pair_indices = torch.tensor([[0, 1]], dtype=torch.long)
    loss = compute_consistency_loss(logits, pair_indices, REV_PERM)
    assert loss.item() > 0.0


def test_mask_assertion_only_when_lam_is_positive():
    assert_consistency_mask(0, 0.0)
    with pytest.raises(AssertionError):
        assert_consistency_mask(0, 1.0)

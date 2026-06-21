from utils.optional_deps import skip_if_deps_not_installed

from torchjd.aggregation import ConstantWeighting, UPGrad
from torchjd.linalg import QuadprogProjector

skip_if_deps_not_installed(QuadprogProjector)

import torch
from pytest import mark
from torch import Tensor
from torch.testing import assert_close
from utils.tensors import ones_, randn_, tensor_, zeros_

from torchjd._linalg import DualConeProjector, PSDMatrix
from torchjd.aggregation._upgrad import UPGradWeighting

from ._asserts import (
    assert_expected_structure,
    assert_linear_under_scaling,
    assert_non_conflicting,
    assert_non_differentiable,
    assert_permutation_invariant,
    assert_strongly_stationary,
)
from ._inputs import non_strong_matrices, scaled_matrices, typical_matrices

scaled_pairs = [(UPGrad(), matrix) for matrix in scaled_matrices]
typical_pairs = [(UPGrad(), matrix) for matrix in typical_matrices]
non_strong_pairs = [(UPGrad(), matrix) for matrix in non_strong_matrices]
requires_grad_pairs = [(UPGrad(), ones_(3, 5, requires_grad=True))]


@mark.parametrize(["aggregator", "matrix"], scaled_pairs + typical_pairs)
def test_expected_structure(aggregator: UPGrad, matrix: Tensor) -> None:
    assert_expected_structure(aggregator, matrix)


@mark.parametrize(["aggregator", "matrix"], typical_pairs)
def test_non_conflicting(aggregator: UPGrad, matrix: Tensor) -> None:
    assert_non_conflicting(aggregator, matrix, atol=4e-04, rtol=4e-04)


@mark.parametrize(["aggregator", "matrix"], typical_pairs)
def test_permutation_invariant(aggregator: UPGrad, matrix: Tensor) -> None:
    assert_permutation_invariant(aggregator, matrix, n_runs=5, atol=5e-07, rtol=5e-07)


@mark.parametrize(["aggregator", "matrix"], typical_pairs)
def test_linear_under_scaling(aggregator: UPGrad, matrix: Tensor) -> None:
    assert_linear_under_scaling(aggregator, matrix, n_runs=5, atol=6e-02, rtol=6e-02)


@mark.parametrize(["aggregator", "matrix"], non_strong_pairs)
def test_strongly_stationary(aggregator: UPGrad, matrix: Tensor) -> None:
    assert_strongly_stationary(aggregator, matrix, threshold=5e-03)


@mark.parametrize(["aggregator", "matrix"], requires_grad_pairs)
def test_non_differentiable(aggregator: UPGrad, matrix: Tensor) -> None:
    assert_non_differentiable(aggregator, matrix)


def test_representations() -> None:
    A = UPGrad(pref_vector=None, projector=QuadprogProjector(norm_eps=0.001, reg_eps=0.01))
    assert (
        repr(A) == "UPGrad(pref_vector=None, projector=QuadprogProjector(norm_eps=0.001, "
        "reg_eps=0.01))"
    )
    assert str(A) == "UPGrad"

    A = UPGrad(
        pref_vector=torch.tensor([1.0, 2.0, 3.0], device="cpu"),
        projector=QuadprogProjector(norm_eps=0.001, reg_eps=0.01),
    )
    assert (
        repr(A) == "UPGrad(pref_vector=tensor([1., 2., 3.]), projector=QuadprogProjector("
        "norm_eps=0.001, reg_eps=0.01))"
    )
    assert str(A) == "UPGrad([1., 2., 3.])"


def test_pref_vector_setter_updates_value() -> None:
    A = UPGrad()
    new_pref = torch.tensor([1.0, 2.0, 3.0])
    A.pref_vector = new_pref
    assert A.pref_vector is new_pref
    assert isinstance(A.gramian_weighting.weighting, ConstantWeighting)
    assert A.gramian_weighting.weighting.weights is new_pref


def test_projector_getter_returns_default() -> None:
    A = UPGrad()
    assert isinstance(A.projector, QuadprogProjector)


def test_projector_setter_updates_value() -> None:
    A = UPGrad()
    new_projector = QuadprogProjector(norm_eps=0.001, reg_eps=0.01)
    A.projector = new_projector
    assert A.projector is new_projector
    assert A.gramian_weighting.projector is new_projector


class _RaisingProjector(DualConeProjector):
    """Test helper that fails the test if the projector is ever invoked."""

    def __call__(self, U: Tensor, G: PSDMatrix) -> Tensor:
        raise AssertionError(
            f"Projector should not be called on a fully-zero Gramian. "
            f"Got U with shape {tuple(U.shape)} and G with shape {tuple(G.shape)}.",
        )


def test_skip_trivial_rows_weight_is_zero_at_trivial_position() -> None:
    """
    When a Jacobian row is fully zero, the corresponding entry of the returned weights must be
    exactly zero (it carries no useful information and would be multiplied against a zero row).
    """

    J = torch.cat([randn_(3, 5), zeros_(1, 5)], dim=0)
    gramian = J @ J.T

    weights = UPGradWeighting()(gramian)

    assert weights[3].item() == 0.0


def test_skip_trivial_rows_aggregated_gradient_matches_reduced() -> None:
    """
    With a constant pref vector (whose semantics do not depend on the row count), aggregating a
    Jacobian that has a trivial row must give the same gradient as aggregating the
    trivial-row-removed Jacobian with the pref vector sliced accordingly.
    """

    pref_full = tensor_([0.3, 0.7, 0.5, 0.4])
    pref_reduced = tensor_([0.3, 0.7, 0.4])

    J_full = torch.stack(
        [
            randn_(6),
            randn_(6),
            zeros_(6),  # trivial row
            randn_(6),
        ],
    )
    J_reduced = torch.stack([J_full[0], J_full[1], J_full[3]])

    weights_full = UPGradWeighting(pref_vector=pref_full)(J_full @ J_full.T)
    weights_reduced = UPGradWeighting(pref_vector=pref_reduced)(J_reduced @ J_reduced.T)

    assert weights_full[2].item() == 0.0
    assert_close(weights_full @ J_full, weights_reduced @ J_reduced)


def test_skip_trivial_rows_all_zero_gramian_short_circuits_projector() -> None:
    """
    When every Jacobian row is zero, the projector must be bypassed entirely (it would receive a
    degenerate problem) and the returned weight vector must be zero.
    """

    gramian = zeros_(4, 4)
    weighting = UPGradWeighting(projector=_RaisingProjector())

    weights = weighting(gramian)

    assert_close(weights, zeros_(4))

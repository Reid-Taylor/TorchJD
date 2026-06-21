import torch
from pytest import raises
from utils.asserts import assert_has_jac, assert_jac_close
from utils.tensors import randn_, tensor_

from torchjd.autojac import Incidence, backward, build_incidence, jd_backward


def _make_simple_problem() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Returns p0, p1 (params) and losses y0, y1, y2 with mixed incidence:
    y0 depends on (p0, p1), y1 depends on (p0,), y2 depends on (p1,).
    """
    p0 = tensor_([1.0, 2.0], requires_grad=True)
    p1 = tensor_([3.0, 4.0], requires_grad=True)
    y0 = (p0 * p1).sum()
    y1 = (p0**2).sum()
    y2 = (p1**3).sum()
    return p0, p1, y0, y1, y2


def test_dense_inferred_matches_backward() -> None:
    """When the incidence is inferred and dense (every loss depends on every param), ``jd_backward``
    should match ``backward`` exactly."""

    p0_a = tensor_([1.0, 2.0], requires_grad=True)
    p1_a = tensor_([3.0, 4.0], requires_grad=True)
    y0_a = (p0_a * p1_a).sum()
    y1_a = (p0_a * p1_a + 1.0).sum()
    backward([y0_a, y1_a])

    p0_b = tensor_([1.0, 2.0], requires_grad=True)
    p1_b = tensor_([3.0, 4.0], requires_grad=True)
    y0_b = (p0_b * p1_b).sum()
    y1_b = (p0_b * p1_b + 1.0).sum()
    jd_backward([y0_b, y1_b], [p0_b, p1_b])

    assert_jac_close(p0_a, p0_b.jac)  # ty: ignore[unresolved-attribute]
    assert_jac_close(p1_a, p1_b.jac)  # ty: ignore[unresolved-attribute]


def test_inferred_incidence_zeros_non_incident_rows() -> None:
    """Inferred incidence should produce structural zero rows for losses a parameter does not
    depend on."""

    p0, p1, y0, y1, y2 = _make_simple_problem()

    jd_backward([y0, y1, y2], [p0, p1])

    assert_has_jac(p0)
    assert_has_jac(p1)
    assert p0.jac.shape == (3, 2)  # ty: ignore[unresolved-attribute]
    assert p1.jac.shape == (3, 2)  # ty: ignore[unresolved-attribute]

    # p0 only participates in y0 and y1
    assert torch.allclose(p0.jac[0], p1.detach())  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p0.jac[1], 2.0 * p0.detach())  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p0.jac[2], torch.zeros_like(p0))  # ty: ignore[unresolved-attribute]

    # p1 only participates in y0 and y2
    assert torch.allclose(p1.jac[0], p0.detach())  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p1.jac[1], torch.zeros_like(p1))  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p1.jac[2], 3.0 * p1.detach() ** 2)  # ty: ignore[unresolved-attribute]


def test_user_provided_incidence_matches_inferred() -> None:
    """A user-supplied incidence that mirrors the autograd graph should produce the same result as
    the inferred one."""

    p0_a, p1_a, y0_a, y1_a, y2_a = _make_simple_problem()
    p0_b, p1_b, y0_b, y1_b, y2_b = _make_simple_problem()

    jd_backward([y0_a, y1_a, y2_a], [p0_a, p1_a])

    incidence = Incidence(n_losses=3, param_to_losses={p0_b: [0, 1], p1_b: [0, 2]})
    jd_backward([y0_b, y1_b, y2_b], [p0_b, p1_b], incidence=incidence)

    assert_jac_close(p0_a, p0_b.jac)  # ty: ignore[unresolved-attribute]
    assert_jac_close(p1_a, p1_b.jac)  # ty: ignore[unresolved-attribute]


def test_build_incidence_matches_user_specified() -> None:
    """``build_incidence`` should produce an Incidence equivalent to the manual specification."""

    p0, p1, y0, y1, y2 = _make_simple_problem()

    incidence = build_incidence([y0, y1, y2], [p0, p1])
    assert incidence.n_losses == 3
    assert incidence.loss_indices_for(p0) == (0, 1)
    assert incidence.loss_indices_for(p1) == (0, 2)


def test_param_with_no_incidence_is_skipped() -> None:
    """A parameter not connected to any loss should not get a ``.jac`` attribute."""

    p_used = tensor_([1.0, 2.0], requires_grad=True)
    p_unused = tensor_([5.0, 6.0], requires_grad=True)
    y = (p_used**2).sum()

    jd_backward([y], [p_used, p_unused])

    assert_has_jac(p_used)
    assert getattr(p_unused, "jac", None) is None


def test_grouping_handles_multiple_identical_incidences() -> None:
    """Two parameters sharing the same incidence pattern should be jointly grouped and produce
    correct Jacobians."""

    p0 = tensor_([1.0, 2.0], requires_grad=True)
    p1 = tensor_([3.0, 4.0], requires_grad=True)
    q0 = tensor_([5.0, 6.0], requires_grad=True)
    # p0 and p1 both depend on y0 only; q0 depends only on y1.
    y0 = (p0 + p1).sum()
    y1 = (q0**2).sum()

    jd_backward([y0, y1], [p0, p1, q0])

    assert p0.jac.shape == (2, 2)  # ty: ignore[unresolved-attribute]
    assert p1.jac.shape == (2, 2)  # ty: ignore[unresolved-attribute]
    assert q0.jac.shape == (2, 2)  # ty: ignore[unresolved-attribute]

    ones_like_p0 = torch.ones_like(p0)
    zeros_like_p0 = torch.zeros_like(p0)
    assert torch.allclose(p0.jac[0], ones_like_p0)  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p0.jac[1], zeros_like_p0)  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p1.jac[0], ones_like_p0)  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p1.jac[1], zeros_like_p0)  # ty: ignore[unresolved-attribute]
    assert torch.allclose(q0.jac[0], torch.zeros_like(q0))  # ty: ignore[unresolved-attribute]
    assert torch.allclose(q0.jac[1], 2.0 * q0.detach())  # ty: ignore[unresolved-attribute]


def test_epsilon_prunes_small_rows() -> None:
    """A row whose 2-norm is below ``epsilon * frobenius`` should be zeroed."""

    p0 = tensor_([1.0, 2.0], requires_grad=True)
    s_big = tensor_(1.0, requires_grad=True)
    s_small = tensor_(1e-6, requires_grad=True)
    y0 = (p0 * s_big).sum()
    y1 = (p0 * s_small).sum()

    incidence = Incidence(n_losses=2, param_to_losses={p0: [0, 1]})
    jd_backward([y0, y1], [p0], incidence=incidence, epsilon=1e-3)

    # Row 0 dominates the Frobenius norm; row 1 should be pruned to zero.
    assert torch.allclose(p0.jac[0], s_big.detach() * torch.ones_like(p0))  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p0.jac[1], torch.zeros_like(p0))  # ty: ignore[unresolved-attribute]


def test_epsilon_zero_disables_pruning() -> None:
    """``epsilon=0.0`` (the default) should keep all rows, even tiny ones."""

    p0 = tensor_([1.0, 2.0], requires_grad=True)
    s_big = tensor_(1.0, requires_grad=True)
    s_small = tensor_(1e-6, requires_grad=True)
    y0 = (p0 * s_big).sum()
    y1 = (p0 * s_small).sum()

    jd_backward([y0, y1], [p0])

    assert torch.allclose(p0.jac[0], s_big.detach() * torch.ones_like(p0))  # ty: ignore[unresolved-attribute]
    assert torch.allclose(p0.jac[1], s_small.detach() * torch.ones_like(p0))  # ty: ignore[unresolved-attribute]


def test_rejects_mismatched_n_losses() -> None:
    """An incidence whose ``n_losses`` does not match the actual loss count should be rejected."""

    p0, p1, y0, y1, y2 = _make_simple_problem()
    incidence = Incidence(n_losses=2, param_to_losses={p0: [0], p1: [1]})

    with raises(ValueError):
        jd_backward([y0, y1, y2], [p0, p1], incidence=incidence)


def test_rejects_empty_losses() -> None:
    p0 = tensor_([1.0], requires_grad=True)
    with raises(ValueError):
        jd_backward([], [p0])


def test_rejects_invalid_epsilon() -> None:
    p0 = tensor_([1.0], requires_grad=True)
    y = p0.sum()
    with raises(ValueError):
        jd_backward([y], [p0], epsilon=-0.1)
    with raises(ValueError):
        jd_backward([y], [p0], epsilon=1.0)


def test_retain_graph_allows_repeated_backward() -> None:
    """With ``retain_graph=True``, calling ``jd_backward`` twice should succeed."""

    p0 = randn_(3, requires_grad=True)
    y0 = p0.pow(2).sum()
    y1 = p0.pow(3).sum()

    jd_backward([y0, y1], [p0], retain_graph=True)
    first_jac = p0.jac.clone()  # ty: ignore[unresolved-attribute]
    jd_backward([y0, y1], [p0])
    # Accumulation should have doubled the .jac field.
    assert torch.allclose(p0.jac, 2.0 * first_jac)  # ty: ignore[unresolved-attribute]

from pytest import raises
from utils.tensors import tensor_

from torchjd.autojac import Incidence, build_incidence


def test_incidence_basic_construction() -> None:
    p0 = tensor_([1.0, 2.0], requires_grad=True)
    p1 = tensor_([3.0, 4.0], requires_grad=True)

    incidence = Incidence(n_losses=3, param_to_losses={p0: [0, 2], p1: [1]})

    assert incidence.n_losses == 3
    assert incidence.loss_indices_for(p0) == (0, 2)
    assert incidence.loss_indices_for(p1) == (1,)
    assert p0 in incidence
    assert p1 in incidence


def test_incidence_dedup_and_sort() -> None:
    p0 = tensor_([1.0, 2.0], requires_grad=True)

    incidence = Incidence(n_losses=4, param_to_losses={p0: [3, 0, 3, 1]})

    assert incidence.loss_indices_for(p0) == (0, 1, 3)


def test_incidence_unknown_param_returns_empty() -> None:
    p0 = tensor_([1.0], requires_grad=True)
    p1 = tensor_([1.0], requires_grad=True)

    incidence = Incidence(n_losses=2, param_to_losses={p0: [0]})

    assert incidence.loss_indices_for(p1) == ()
    assert p1 not in incidence


def test_incidence_rejects_negative_n_losses() -> None:
    with raises(ValueError):
        Incidence(n_losses=-1, param_to_losses={})


def test_incidence_rejects_out_of_range_indices() -> None:
    p0 = tensor_([1.0], requires_grad=True)
    with raises(ValueError):
        Incidence(n_losses=2, param_to_losses={p0: [2]})
    with raises(ValueError):
        Incidence(n_losses=2, param_to_losses={p0: [-1]})


def test_build_incidence_full_dependency() -> None:
    p0 = tensor_([1.0, 2.0], requires_grad=True)
    p1 = tensor_([1.0, 2.0], requires_grad=True)
    p2 = tensor_([3.0, 4.0], requires_grad=True)

    f1 = tensor_([-1.0, 1.0]) @ p0
    f2 = (p0**2).sum() + p0.norm()
    y1 = f1 * p1[0] + f2 * p1[1]
    y2 = f1 * p2[0] + f2 * p2[1]

    incidence = build_incidence([y1, y2], [p0])

    assert incidence.n_losses == 2
    assert incidence.loss_indices_for(p0) == (0, 1)


def test_build_incidence_partial_dependency() -> None:
    # Two parameters where loss 0 depends only on p0 and loss 1 only on p1.
    p0 = tensor_([1.0, 2.0], requires_grad=True)
    p1 = tensor_([3.0, 4.0], requires_grad=True)
    task1_param = tensor_([5.0], requires_grad=True)
    task2_param = tensor_([6.0], requires_grad=True)

    f0 = (p0**2).sum()
    f1 = (p1**2).sum()
    y1 = f0 * task1_param
    y2 = f1 * task2_param

    incidence = build_incidence([y1, y2], [p0, p1])

    assert incidence.n_losses == 2
    assert incidence.loss_indices_for(p0) == (0,)
    assert incidence.loss_indices_for(p1) == (1,)


def test_build_incidence_skips_unconnected_params() -> None:
    p0 = tensor_([1.0, 2.0], requires_grad=True)
    p_unused = tensor_([3.0], requires_grad=True)

    f = (p0**2).sum()
    y1 = f * tensor_(1.0, requires_grad=True)
    y2 = f * tensor_(2.0, requires_grad=True)

    incidence = build_incidence([y1, y2], [p0, p_unused])

    assert incidence.n_losses == 2
    assert incidence.loss_indices_for(p0) == (0, 1)
    assert incidence.loss_indices_for(p_unused) == ()

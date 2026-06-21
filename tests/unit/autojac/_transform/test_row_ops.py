import torch
from pytest import raises
from utils.dict_assertions import assert_tensor_dicts_are_close
from utils.tensors import tensor_, zeros_

from torchjd.autojac._transform._row_ops import _EpsilonPruneRows, _ExpandRows, _SliceRows


def test_slice_rows_selects_subset() -> None:
    key = zeros_([3])
    value = tensor_([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    slicer = _SliceRows([0, 2])

    output = slicer({key: value})

    expected = {key: tensor_([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])}
    assert_tensor_dicts_are_close(output, expected)


def test_slice_rows_empty() -> None:
    key = zeros_([3])
    value = tensor_([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    slicer = _SliceRows([])

    output = slicer({key: value})

    assert key in output
    assert output[key].shape == (0, 3)


def test_expand_rows_zeros_missing_positions() -> None:
    key = zeros_([2])
    partial = tensor_([[1.0, 2.0], [5.0, 6.0]])
    expander = _ExpandRows([0, 2], total_rows=3)

    output = expander({key: partial})

    expected = {key: tensor_([[1.0, 2.0], [0.0, 0.0], [5.0, 6.0]])}
    assert_tensor_dicts_are_close(output, expected)


def test_expand_rows_rejects_mismatched_first_dim() -> None:
    from torchjd.autojac._transform._base import RequirementError

    key = zeros_([2])
    partial = tensor_([[1.0, 2.0]])
    expander = _ExpandRows([0, 2], total_rows=3)

    with raises(RequirementError):
        expander({key: partial})


def test_expand_rows_validates_indices() -> None:
    with raises(ValueError):
        _ExpandRows([3], total_rows=3)
    with raises(ValueError):
        _ExpandRows([-1], total_rows=3)
    with raises(ValueError):
        _ExpandRows([], total_rows=-1)


def test_epsilon_prune_rows_zero_epsilon_is_identity() -> None:
    key = zeros_([2])
    value = tensor_([[0.0, 1e-12], [1.0, 0.0]])
    pruner = _EpsilonPruneRows(0.0)

    output = pruner({key: value})

    assert_tensor_dicts_are_close(output, {key: value})


def test_epsilon_prune_rows_zeros_small_rows() -> None:
    key = zeros_([2])
    value = tensor_([[1.0, 0.0], [1e-6, 0.0]])
    pruner = _EpsilonPruneRows(1e-3)

    output = pruner({key: value})

    expected = {key: tensor_([[1.0, 0.0], [0.0, 0.0]])}
    assert_tensor_dicts_are_close(output, expected)


def test_epsilon_prune_rows_preserves_all_rows_when_equal_norms() -> None:
    key = zeros_([1])
    value = tensor_([[1.0], [1.0]])
    pruner = _EpsilonPruneRows(0.5)

    output = pruner({key: value})

    assert torch.allclose(output[key], value)


def test_epsilon_prune_rows_zero_frobenius_is_noop() -> None:
    key = zeros_([2])
    value = tensor_([[0.0, 0.0], [0.0, 0.0]])
    pruner = _EpsilonPruneRows(0.9)

    output = pruner({key: value})

    assert torch.equal(output[key], value)


def test_epsilon_prune_rows_validates_epsilon() -> None:
    with raises(ValueError):
        _EpsilonPruneRows(-1.0)
    with raises(ValueError):
        _EpsilonPruneRows(float("inf"))
    with raises(ValueError):
        _EpsilonPruneRows(float("nan"))

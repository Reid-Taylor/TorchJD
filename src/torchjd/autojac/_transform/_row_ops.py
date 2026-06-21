from collections.abc import Sequence

import torch
from torch import Tensor

from ._base import RequirementError, TensorDict, Transform


class _SliceRows(Transform):
    """
    Transform from Jacobians to Jacobians that selects a fixed subset of rows (i.e. of the first
    dimension) from each value in the input TensorDict.

    The set of keys of the resulting dict is unchanged.

    :param row_indices: The sorted, unique row indices to keep from each Jacobian value.
    """

    def __init__(self, row_indices: Sequence[int]) -> None:
        self._row_indices = tuple(row_indices)

    def __call__(self, jacobians: TensorDict, /) -> TensorDict:
        if len(self._row_indices) == 0:
            return type(jacobians)(
                {
                    key: torch.empty((0, *value.shape[1:]), dtype=value.dtype, device=value.device)
                    for key, value in jacobians.items()
                },
            )
        result: TensorDict = {}
        for key, value in jacobians.items():
            index = torch.tensor(self._row_indices, dtype=torch.long, device=value.device)
            result[key] = value.index_select(0, index)
        return type(jacobians)(result)

    def check_keys(self, input_keys: set[Tensor], /) -> set[Tensor]:
        return input_keys


class _ExpandRows(Transform):
    """
    Transform from Jacobians to Jacobians that expands each value back to a fixed total number of
    rows by placing it at the given row indices and zero-filling the remaining rows.

    The set of keys of the resulting dict is unchanged.

    :param row_indices: The sorted, unique row indices at which the input rows should be placed in
        the output. Their count must match the first dimension of every input value.
    :param total_rows: The first dimension of every output value.
    """

    def __init__(self, row_indices: Sequence[int], total_rows: int) -> None:
        if total_rows < 0:
            raise ValueError(f"`total_rows` must be non-negative (got {total_rows}).")
        for idx in row_indices:
            if not 0 <= idx < total_rows:
                raise ValueError(
                    f"Row index {idx} is out of range for `total_rows={total_rows}`.",
                )
        self._row_indices = tuple(row_indices)
        self._total_rows = total_rows

    def __call__(self, partial_jacobians: TensorDict, /) -> TensorDict:
        result: TensorDict = {}
        for key, value in partial_jacobians.items():
            if value.shape[0] != len(self._row_indices):
                raise RequirementError(
                    f"Expected first dimension {len(self._row_indices)} for `_ExpandRows` input, "
                    f"got {value.shape[0]}.",
                )
            full = torch.zeros(
                (self._total_rows, *value.shape[1:]), dtype=value.dtype, device=value.device
            )
            if len(self._row_indices) > 0:
                index = torch.tensor(self._row_indices, dtype=torch.long, device=value.device)
                full.index_copy_(0, index, value)
            result[key] = full
        return type(partial_jacobians)(result)

    def check_keys(self, input_keys: set[Tensor], /) -> set[Tensor]:
        return input_keys


class _EpsilonPruneRows(Transform):
    """
    Transform from Jacobians to Jacobians that zeros out rows of each per-key Jacobian whose
    2-norm is below ``epsilon`` times the Frobenius norm of that Jacobian.

    The set of keys of the resulting dict is unchanged.

    :param epsilon: The significance threshold. Must be non-negative and finite. When ``0.0``,
        this transform is the identity.
    """

    def __init__(self, epsilon: float) -> None:
        if not (epsilon >= 0.0 and epsilon < float("inf")):
            raise ValueError(f"`epsilon` must be a non-negative finite float (got {epsilon}).")
        self._epsilon = epsilon

    def __call__(self, jacobians: TensorDict, /) -> TensorDict:
        if self._epsilon == 0.0:
            return jacobians
        result: TensorDict = {}
        for key, value in jacobians.items():
            if value.numel() == 0 or value.shape[0] == 0:
                result[key] = value
                continue
            flat = value.reshape(value.shape[0], -1)
            row_norms = flat.norm(dim=1)
            frobenius = row_norms.norm()
            if frobenius.item() == 0.0:
                result[key] = value
                continue
            threshold = self._epsilon * frobenius
            mask = row_norms >= threshold
            broadcast_shape = (-1,) + (1,) * (value.ndim - 1)
            result[key] = value * mask.view(broadcast_shape).to(value.dtype)
        return type(jacobians)(result)

    def check_keys(self, input_keys: set[Tensor], /) -> set[Tensor]:
        return input_keys

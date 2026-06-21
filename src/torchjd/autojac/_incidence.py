from collections.abc import Iterable, Mapping, Sequence

from torch import Tensor

from ._utils import as_checked_ordered_set, get_leaf_tensors


class Incidence:
    """
    Sparse loss-parameter incidence used by :func:`jd_backward` to skip the computation of
    trivially zero Jacobian rows for parameters that some losses do not depend on.

    The incidence is keyed by parameter and stores, for each parameter, the (sorted) list of loss
    indices that depend on it.

    :param n_losses: The total number of losses (i.e. the first dimension of the Jacobians
        produced by :func:`jd_backward`).
    :param param_to_losses: Mapping from each parameter to the set of loss indices that depend on
        it. Loss indices must be in ``[0, n_losses)``.
    """

    def __init__(
        self,
        n_losses: int,
        param_to_losses: Mapping[Tensor, Iterable[int]],
    ) -> None:
        if n_losses < 0:
            raise ValueError(f"`n_losses` must be non-negative (got {n_losses}).")

        self._n_losses = n_losses
        self._param_to_losses: dict[Tensor, tuple[int, ...]] = {}
        for param, indices in param_to_losses.items():
            sorted_unique = sorted(set(indices))
            for idx in sorted_unique:
                if not 0 <= idx < n_losses:
                    raise ValueError(
                        f"Loss index {idx} is out of range for `n_losses={n_losses}`.",
                    )
            self._param_to_losses[param] = tuple(sorted_unique)

    @property
    def n_losses(self) -> int:
        return self._n_losses

    def loss_indices_for(self, param: Tensor) -> tuple[int, ...]:
        """
        Returns the sorted tuple of loss indices that depend on the given parameter. Returns an
        empty tuple if the parameter is unknown or has no dependent loss.

        :param param: The parameter to query.
        """

        return self._param_to_losses.get(param, ())

    def __contains__(self, param: object) -> bool:
        return param in self._param_to_losses


def build_incidence(
    losses: Sequence[Tensor] | Tensor,
    params: Iterable[Tensor],
) -> Incidence:
    """
    Builds an :class:`Incidence` by traversing the autograd graph of each loss and recording which
    parameters from ``params`` are reachable from said loss.

    This helper should be called once at the beginning of training and the resulting
    :class:`Incidence` reused across optimization steps to avoid recomputing the incidence on every
    call to :func:`jd_backward`.

    :param losses: The losses, in the same order they will later be passed to :func:`jd_backward`.
    :param params: The parameters whose incidence should be computed.
    """

    losses_ = as_checked_ordered_set(losses, "losses")
    params_set: set[Tensor] = set(params)
    param_to_losses: dict[Tensor, list[int]] = {param: [] for param in params_set}

    for loss_index, loss in enumerate(losses_):
        loss_leaves = get_leaf_tensors(tensors=[loss], excluded=[])
        for leaf in loss_leaves:
            if leaf in params_set:
                param_to_losses[leaf].append(loss_index)

    return Incidence(n_losses=len(losses_), param_to_losses=param_to_losses)

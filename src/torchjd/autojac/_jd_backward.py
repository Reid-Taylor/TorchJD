from collections.abc import Iterable, Sequence

from torch import Tensor

from ._incidence import Incidence, build_incidence
from ._transform import (
    AccumulateJac,
    Conjunction,
    Diagonalize,
    Init,
    Jac,
    OrderedSet,
    Transform,
    _EpsilonPruneRows,
    _ExpandRows,
)
from ._utils import as_checked_ordered_set, check_optional_positive_chunk_size


def jd_backward(
    losses: Sequence[Tensor] | Tensor,
    params: Iterable[Tensor],
    *,
    incidence: Incidence | None = None,
    epsilon: float = 0.0,
    retain_graph: bool = False,
    parallel_chunk_size: int | None = None,
) -> None:
    r"""
    Computes the per-loss Jacobian of each parameter in ``params`` and accumulates the result in
    the ``.jac`` field of each parameter.

    For each parameter ``p`` and each loss ``losses[i]``, the row ``p.jac[i]`` is set to
    ``grad(losses[i], p)`` if the ``(p, i)`` pair is marked as active in the incidence, and to
    zero otherwise. When ``incidence`` is ``None``, it is inferred by walking the autograd graph
    of each loss.

    Unlike :func:`mtl_backward`, this entrypoint makes no distinction between *shared* and
    *task-specific* parameters: any parameter may depend on any subset of losses. The
    aggregation of the resulting per-parameter Jacobians is left to the caller (typically via an
    :class:`~torchjd.aggregation.Aggregator` after the backward pass).

    :param losses: The losses to differentiate, in a fixed order. Each loss should usually be a
        scalar tensor; non-scalar losses are supported and contribute as many rows as they have
        elements.
    :param params: The parameters whose Jacobians must be computed. They must have
        ``requires_grad`` set to ``True``. Parameters with no incident loss are silently skipped.
    :param incidence: Optional sparse loss-parameter incidence. When provided, the Jacobian rows
        for ``(loss, parameter)`` pairs that the incidence marks as inactive are filled with
        structural zeros instead of being computed by a VJP. Build the incidence once for a given
        model topology with :func:`build_incidence` and reuse it across optimization steps. When
        ``None``, the incidence is inferred from the autograd graph.
    :param epsilon: Per-parameter Frobenius-relative significance threshold. For each parameter
        ``p``, any computed Jacobian row whose 2-norm is below
        :math:`\epsilon \cdot \lVert J_p \rVert_F` is set to zero before accumulation. ``0.0``
        (the default) disables pruning. Must satisfy ``0 <= epsilon < 1``.
    :param retain_graph: If ``False``, the graphs used to compute the gradients will be freed.
        Defaults to ``False``.
    :param parallel_chunk_size: The number of scalars to differentiate simultaneously. If set to
        ``None``, all coordinates of the (per-group) losses will be differentiated in parallel at
        once. If set to ``1``, all coordinates will be differentiated sequentially. A larger
        value results in faster differentiation but higher memory usage. Defaults to ``None``.
    """

    check_optional_positive_chunk_size(parallel_chunk_size)
    _check_epsilon(epsilon)

    losses_ = as_checked_ordered_set(losses, "losses")
    params_ = OrderedSet(params)

    if len(losses_) == 0:
        raise ValueError("`losses` cannot be empty.")

    if incidence is None:
        incidence = build_incidence(list(losses_), params_)
    elif incidence.n_losses != len(losses_):
        raise ValueError(
            f"`incidence.n_losses` ({incidence.n_losses}) does not match the number of `losses` "
            f"({len(losses_)}).",
        )

    transform = _create_jd_transform(
        losses=losses_,
        params=params_,
        incidence=incidence,
        retain_graph=retain_graph,
        parallel_chunk_size=parallel_chunk_size,
        epsilon=epsilon,
    )
    transform({})


def _create_jd_transform(
    losses: OrderedSet[Tensor],
    params: OrderedSet[Tensor],
    incidence: Incidence,
    retain_graph: bool,
    parallel_chunk_size: int | None,
    epsilon: float,
) -> Transform:
    """
    Builds the backward transform for :func:`jd_backward`.

    Parameters are grouped by identical incidence pattern. For each group, the corresponding
    subset of losses is diagonalized and differentiated with respect to that group's parameters,
    yielding partial Jacobians whose rows correspond to the incident losses. Each partial
    Jacobian is optionally pruned by ``epsilon`` and expanded back to ``len(losses)`` rows by
    inserting zeros at non-incident positions, before being accumulated into the ``.jac`` field.

    Parameters with empty incidence are skipped entirely.
    """

    total_rows = len(losses)
    losses_list = list(losses)

    groups: dict[tuple[int, ...], list[Tensor]] = {}
    for param in params:
        row_indices = incidence.loss_indices_for(param)
        if len(row_indices) == 0:
            continue
        groups.setdefault(row_indices, []).append(param)

    group_items = list(groups.items())
    n_groups = len(group_items)

    group_transforms: list[Transform] = []
    for group_index, (row_indices, group_params) in enumerate(group_items):
        is_last = group_index == n_groups - 1
        group_retain_graph = retain_graph if is_last else True

        subset_losses = OrderedSet([losses_list[i] for i in row_indices])
        group_param_set = OrderedSet(group_params)

        init = Init(subset_losses)
        diagonalize = Diagonalize(subset_losses)
        jac = Jac(subset_losses, group_param_set, parallel_chunk_size, group_retain_graph)
        prune = _EpsilonPruneRows(epsilon)
        expand = _ExpandRows(row_indices, total_rows)
        accumulate = AccumulateJac()

        group_transforms.append(accumulate << expand << prune << jac << diagonalize << init)

    if len(group_transforms) == 1:
        return group_transforms[0]
    return Conjunction(group_transforms)


def _check_epsilon(epsilon: float) -> None:
    if not (epsilon >= 0.0 and epsilon < 1.0):
        raise ValueError(f"`epsilon` must be a finite float bounded by [0,1), got {epsilon}.")

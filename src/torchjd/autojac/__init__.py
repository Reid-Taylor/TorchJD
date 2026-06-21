"""
This package enables Jacobian descent, through the ``backward`` and ``mtl_backward`` functions, which
are meant to replace the call to ``torch.backward`` or ``loss.backward`` in gradient descent. To
combine the information of the Jacobian, an aggregator from the ``aggregation`` package has to be
used.
"""

from ._backward import backward
from ._incidence import Incidence, build_incidence
from ._jac import jac
from ._jac_to_grad import jac_to_grad
from ._jd_backward import jd_backward
from ._mtl_backward import mtl_backward

__all__ = [
    "Incidence",
    "backward",
    "build_incidence",
    "jac",
    "jac_to_grad",
    "jd_backward",
    "mtl_backward",
]

"""Interval and point metrics.

The Winkler score and interval coverage used to be implemented here by hand
(``metrics_utils.py``). ``utilsforecast >= 0.2.17`` ships both, with the same
definition, so they are re-exported to keep one import path for the book.
"""

from utilsforecast.losses import (  # noqa: F401
    coverage,
    mae,
    mase,
    rmse,
    scaled_crps,
    smape,
    winkler_score,
)

__all__ = ["coverage", "mae", "mase", "rmse", "scaled_crps", "smape", "winkler_score"]

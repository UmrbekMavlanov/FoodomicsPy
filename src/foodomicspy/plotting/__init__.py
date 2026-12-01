from .eda import plot_y_distribution

from .spectroscopy import (
    plot_nmr_interactive,
    plot_ftir_interactive,
    plot_nir_interactive
)

from .statistics import (
    plot_correlation_bubbles,
)

from .pls import (
    plot_pls,
    plot_pls_predictions,
    plot_pls_residuals,
    plot_pls_components,
    plot_pls_coefficients,
    plot_pls_scores,
    plot_pls_vip
)

from .utils import save_figure


__all__ = [
    "plot_y_distribution",
    "plot_nmr_interactive",
    "plot_ftir_interactive",
    "plot_nir_interactive",
    "plot_correlation_bubbles",

    # PLS
    "plot_pls",
    "plot_pls_predictions",
    "plot_pls_residuals",
    "plot_pls_components",
    "plot_pls_coefficients",
    "plot_pls_scores",
    "plot_pls_vip",

    "save_figure",
]
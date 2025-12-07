from .metrics import compute_error, evaluate_model
from .visualization import plot_solution, plot_loss_history, plot_displacement_components
from .fem_metrics import (
    load_fem_data,
    compute_l2_error,
    compute_relative_l2_error,
    compute_tip_displacement,
    evaluate_fem_comparison,
    print_metrics,
    save_metrics
)

__all__ = [
    'compute_error',
    'evaluate_model',
    'plot_solution',
    'plot_loss_history',
    'plot_displacement_components',
    'load_fem_data',
    'compute_l2_error',
    'compute_relative_l2_error',
    'compute_tip_displacement',
    'evaluate_fem_comparison',
    'print_metrics',
    'save_metrics'
]
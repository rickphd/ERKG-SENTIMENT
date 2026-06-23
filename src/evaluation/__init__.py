"""
Módulo de evaluación para modelos de Deep Learning.

Proporciona métricas comprehensivas, funciones de compute_metrics para Trainer,
y utilidades de visualización.
"""

from .dl_metrics import (
    compute_classification_metrics,
    create_compute_metrics,
    evaluate_model,
    plot_confusion_matrix,
    plot_training_history,
)

__all__ = [
    "compute_classification_metrics",
    "create_compute_metrics",
    "evaluate_model",
    "plot_confusion_matrix",
    "plot_training_history",
]

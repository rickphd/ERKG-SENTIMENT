"""
Módulo de entrenamiento para modelos de Deep Learning.

Este paquete contiene utilidades para entrenar modelos con Hugging Face Trainer,
incluyendo custom trainers, callbacks y configuraciones optimizadas.
"""

from .dl_trainer import DLTrainer, create_training_args

__all__ = [
    "DLTrainer",
    "create_training_args",
]

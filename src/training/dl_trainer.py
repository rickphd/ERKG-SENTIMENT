"""
Utilidades de entrenamiento para modelos de Deep Learning con Hugging Face.

Proporciona wrappers sobre Trainer con configuraciones optimizadas y callbacks
personalizados para seguimiento de progreso, early stopping y logging.
"""

import os
from typing import Dict, Optional, Any, List
from pathlib import Path

import torch
from transformers import (
    Trainer,
    TrainingArguments,
    TrainerCallback,
    EarlyStoppingCallback,
)
from transformers.trainer_utils import IntervalStrategy
from tqdm.auto import tqdm


class ProgressCallback(TrainerCallback):
    """
    Callback personalizado para mostrar barras de progreso durante el entrenamiento.
    
    Muestra progreso de epochs y steps con métricas en tiempo real.
    """
    
    def __init__(self):
        super().__init__()
        self.epoch_pbar = None
        self.step_pbar = None
        
    def on_train_begin(self, args, state, control, **kwargs):
        """Inicializa barra de progreso al comenzar entrenamiento."""
        if state.max_steps > 0:
            self.epoch_pbar = tqdm(
                total=args.num_train_epochs,
                desc="Epochs",
                position=0,
                leave=True
            )
            
    def on_epoch_begin(self, args, state, control, **kwargs):
        """Inicializa barra de progreso para el epoch actual."""
        steps_per_epoch = state.max_steps // args.num_train_epochs
        self.step_pbar = tqdm(
            total=steps_per_epoch,
            desc=f"Epoch {int(state.epoch) + 1}/{args.num_train_epochs}",
            position=1,
            leave=False
        )
        
    def on_step_end(self, args, state, control, **kwargs):
        """Actualiza barra de progreso después de cada step."""
        if self.step_pbar is not None:
            self.step_pbar.update(1)
            
            # Mostrar loss si está disponible
            if len(state.log_history) > 0:
                last_log = state.log_history[-1]
                if 'loss' in last_log:
                    self.step_pbar.set_postfix({'loss': f"{last_log['loss']:.4f}"})
                    
    def on_epoch_end(self, args, state, control, **kwargs):
        """Actualiza barra de progreso al finalizar epoch."""
        if self.step_pbar is not None:
            self.step_pbar.close()
            self.step_pbar = None
            
        if self.epoch_pbar is not None:
            self.epoch_pbar.update(1)
            
            # Mostrar métricas de validación si están disponibles
            if len(state.log_history) > 0:
                last_log = state.log_history[-1]
                metrics = {}
                if 'eval_loss' in last_log:
                    metrics['val_loss'] = f"{last_log['eval_loss']:.4f}"
                if 'eval_f1_macro' in last_log:
                    metrics['val_f1'] = f"{last_log['eval_f1_macro']:.4f}"
                if metrics:
                    self.epoch_pbar.set_postfix(metrics)
                    
    def on_train_end(self, args, state, control, **kwargs):
        """Cierra barras de progreso al finalizar."""
        if self.step_pbar is not None:
            self.step_pbar.close()
        if self.epoch_pbar is not None:
            self.epoch_pbar.close()


class DLTrainer(Trainer):
    """
    Trainer personalizado que extiende Hugging Face Trainer.
    
    Añade funcionalidades como:
    - Barras de progreso automáticas
    - Class weights para pérdida
    - Mejor logging de métricas
    - Checkpointing optimizado
    """
    
    def __init__(
        self,
        model,
        args: TrainingArguments,
        train_dataset=None,
        eval_dataset=None,
        compute_metrics=None,
        class_weights: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        Inicializa DLTrainer.
        
        Args:
            model: Modelo PyTorch a entrenar
            args: TrainingArguments de Hugging Face
            train_dataset: Dataset de entrenamiento
            eval_dataset: Dataset de validación
            compute_metrics: Función para calcular métricas
            class_weights: Pesos de clases para loss (tensor de tamaño num_labels)
            **kwargs: Argumentos adicionales para Trainer
        """
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            **kwargs
        )
        
        self.class_weights = class_weights
        
        # Almacenar métricas por epoch para análisis posterior
        self.epoch_metrics: List[Dict[str, float]] = []
        
    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Calcula pérdida con soporte para class weights.
        
        Args:
            model: Modelo a evaluar
            inputs: Batch de inputs
            return_outputs: Si retornar outputs además de loss
            
        Returns:
            loss o (loss, outputs) dependiendo de return_outputs
        """
        labels = inputs.pop("labels")
        
        # Forward pass con class_weights si está disponible
        if self.class_weights is not None:
            outputs = model(**inputs, labels=labels, class_weights=self.class_weights)
        else:
            outputs = model(**inputs, labels=labels)
            
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss
        
    def log(self, logs: Dict[str, float]) -> None:
        """
        Override de log para almacenar métricas por epoch.
        
        Args:
            logs: Dict con métricas a loggear
        """
        super().log(logs)
        
        # Guardar métricas de eval para análisis
        if 'eval_loss' in logs:
            self.epoch_metrics.append(logs.copy())
            
    def get_epoch_metrics(self) -> List[Dict[str, float]]:
        """
        Obtiene métricas de todos los epochs.
        
        Returns:
            Lista de dicts con métricas por epoch
        """
        return self.epoch_metrics


def create_training_args(
    output_dir: str,
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    eval_strategy: str = "epoch",
    save_strategy: str = "epoch",
    load_best_model: bool = True,
    early_stopping_patience: Optional[int] = 3,
    metric_for_best_model: str = "f1_macro",
    gradient_accumulation_steps: int = 1,
    fp16: bool = True,
    seed: int = 42,
    report_to: Optional[List[str]] = None,
    **kwargs
) -> TrainingArguments:
    """
    Crea TrainingArguments con configuraciones óptimas para clasificación.
    
    Args:
        output_dir: Directorio para guardar checkpoints y logs
        num_epochs: Número de epochs a entrenar
        batch_size: Tamaño de batch para entrenamiento
        learning_rate: Learning rate inicial
        warmup_ratio: Proporción de steps para warmup (0.0 a 1.0)
        weight_decay: Weight decay para regularización L2
        eval_strategy: Estrategia de evaluación ("no", "steps", "epoch")
        save_strategy: Estrategia de guardado ("no", "steps", "epoch")
        load_best_model: Si cargar mejor modelo al finalizar
        early_stopping_patience: Epochs sin mejora antes de detener (None para deshabilitar)
        metric_for_best_model: Métrica para determinar mejor modelo
        gradient_accumulation_steps: Steps para acumular gradientes
        fp16: Si usar mixed precision training (recomendado para GPUs modernas)
        seed: Semilla para reproducibilidad
        report_to: Servicios de logging (None, ["tensorboard"], ["wandb"], etc.)
        **kwargs: Argumentos adicionales para TrainingArguments
        
    Returns:
        TrainingArguments configurado
    """
    # Crear directorio si no existe
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Configuración base
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,  # Batch más grande para eval
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        
        # Estrategias de evaluación y guardado
        evaluation_strategy=IntervalStrategy(eval_strategy),
        save_strategy=IntervalStrategy(save_strategy),
        save_total_limit=3,  # Mantener solo últimos 3 checkpoints
        load_best_model_at_end=load_best_model,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=True,  # F1/Accuracy son mejor cuando son mayores
        
        # Optimización
        gradient_accumulation_steps=gradient_accumulation_steps,
        fp16=fp16,  # Mixed precision para velocidad
        fp16_full_eval=fp16,
        
        # Logging
        logging_dir=os.path.join(output_dir, "logs"),
        logging_strategy=IntervalStrategy.STEPS,
        logging_steps=50,
        report_to=report_to if report_to is not None else [],
        
        # Reproducibilidad
        seed=seed,
        data_seed=seed,
        
        # Otras configuraciones
        remove_unused_columns=False,  # No remover columnas automáticamente
        label_names=["labels"],
        disable_tqdm=False,  # Habilitar tqdm (lo usamos con ProgressCallback)
        
        **kwargs
    )
    
    return args


def create_trainer(
    model,
    train_dataset,
    eval_dataset,
    output_dir: str,
    compute_metrics,
    class_weights: Optional[torch.Tensor] = None,
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    early_stopping_patience: Optional[int] = 3,
    show_progress: bool = True,
    **training_kwargs
) -> DLTrainer:
    """
    Crea y configura un DLTrainer completo con callbacks.
    
    Args:
        model: Modelo a entrenar
        train_dataset: Dataset de entrenamiento
        eval_dataset: Dataset de validación
        output_dir: Directorio para checkpoints
        compute_metrics: Función para calcular métricas
        class_weights: Pesos de clases para imbalance
        num_epochs: Número de epochs
        batch_size: Tamaño de batch
        learning_rate: Learning rate
        early_stopping_patience: Patience para early stopping (None para deshabilitar)
        show_progress: Si mostrar barras de progreso
        **training_kwargs: Argumentos adicionales para create_training_args
        
    Returns:
        DLTrainer configurado y listo para entrenar
    """
    # Crear training arguments
    training_args = create_training_args(
        output_dir=output_dir,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        early_stopping_patience=early_stopping_patience,
        **training_kwargs
    )
    
    # Crear callbacks
    callbacks = []
    
    # Progress callback
    if show_progress:
        callbacks.append(ProgressCallback())
        
    # Early stopping callback
    if early_stopping_patience is not None:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=0.0
            )
        )
    
    # Crear trainer
    trainer = DLTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=callbacks,
    )
    
    return trainer


def get_device() -> torch.device:
    """
    Obtiene el device óptimo disponible.
    
    Returns:
        torch.device (cuda si disponible, sino cpu)
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_gpu_info():
    """Imprime información sobre GPUs disponibles."""
    if torch.cuda.is_available():
        print(f"✓ CUDA disponible: {torch.cuda.get_device_name(0)}")
        print(f"✓ Versión CUDA: {torch.version.cuda}")
        print(f"✓ Número de GPUs: {torch.cuda.device_count()}")
        print(f"✓ Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("✗ CUDA no disponible, usando CPU")

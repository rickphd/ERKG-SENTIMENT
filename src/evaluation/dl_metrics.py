"""
Métricas de evaluación para modelos de clasificación de Deep Learning.

Proporciona funciones para calcular métricas comprehensivas (accuracy, F1, precision,
recall), compute_metrics compatible con Hugging Face Trainer, y visualizaciones.
"""

from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns


def compute_classification_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    label_names: Optional[List[str]] = None,
    prefix: str = ""
) -> Dict[str, float]:
    """
    Calcula métricas comprehensivas de clasificación.
    
    Args:
        predictions: Array de predicciones (índices de clase)
        labels: Array de labels verdaderos (índices de clase)
        label_names: Nombres de las clases (opcional)
        prefix: Prefijo para nombres de métricas (ej. "eval_", "test_")
        
    Returns:
        Dict con métricas: accuracy, f1_macro, f1_weighted, precision, recall, etc.
    """
    if label_names is None:
        label_names = [str(i) for i in range(max(max(predictions), max(labels)) + 1)]
    
    # Métricas globales
    metrics = {
        f"{prefix}accuracy": accuracy_score(labels, predictions),
        f"{prefix}f1_macro": f1_score(labels, predictions, average='macro', zero_division=0),
        f"{prefix}f1_weighted": f1_score(labels, predictions, average='weighted', zero_division=0),
        f"{prefix}precision_macro": precision_score(labels, predictions, average='macro', zero_division=0),
        f"{prefix}precision_weighted": precision_score(labels, predictions, average='weighted', zero_division=0),
        f"{prefix}recall_macro": recall_score(labels, predictions, average='macro', zero_division=0),
        f"{prefix}recall_weighted": recall_score(labels, predictions, average='weighted', zero_division=0),
    }
    
    # Métricas por clase
    f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)
    precision_per_class = precision_score(labels, predictions, average=None, zero_division=0)
    recall_per_class = recall_score(labels, predictions, average=None, zero_division=0)
    
    for i, label_name in enumerate(label_names):
        if i < len(f1_per_class):
            metrics[f"{prefix}f1_{label_name}"] = f1_per_class[i]
            metrics[f"{prefix}precision_{label_name}"] = precision_per_class[i]
            metrics[f"{prefix}recall_{label_name}"] = recall_per_class[i]
    
    return metrics


def create_compute_metrics(
    label_names: Optional[List[str]] = None
) -> Callable:
    """
    Crea función compute_metrics compatible con Hugging Face Trainer.
    
    Args:
        label_names: Nombres de las clases (ej. ["neg", "neu", "pos"])
        
    Returns:
        Función compute_metrics(eval_pred) -> Dict[str, float]
    """
    def compute_metrics(eval_pred):
        """
        Calcula métricas a partir de EvalPrediction.
        
        Args:
            eval_pred: EvalPrediction con predictions y label_ids
            
        Returns:
            Dict con métricas
        """
        predictions, labels = eval_pred
        
        # Si predictions son logits, obtener clase predicha
        if len(predictions.shape) > 1:
            predictions = np.argmax(predictions, axis=1)
            
        return compute_classification_metrics(
            predictions=predictions,
            labels=labels,
            label_names=label_names,
            prefix=""
        )
    
    return compute_metrics


def evaluate_model(
    trainer,
    test_dataset,
    label_names: Optional[List[str]] = None,
    print_report: bool = True
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Evalúa modelo en dataset de test y retorna métricas detalladas.
    
    Args:
        trainer: Trainer de Hugging Face (ya entrenado)
        test_dataset: Dataset de test
        label_names: Nombres de las clases
        print_report: Si imprimir classification report
        
    Returns:
        Tuple de (metrics_dict, predictions, true_labels)
    """
    # Predecir en test set
    predictions_output = trainer.predict(test_dataset)
    
    # Extraer predictions y labels
    logits = predictions_output.predictions
    true_labels = predictions_output.label_ids
    predicted_labels = np.argmax(logits, axis=1)
    
    # Calcular métricas
    metrics = compute_classification_metrics(
        predictions=predicted_labels,
        labels=true_labels,
        label_names=label_names,
        prefix="test_"
    )
    
    # Imprimir classification report
    if print_report:
        print("\n" + "="*80)
        print("CLASSIFICATION REPORT")
        print("="*80)
        print(classification_report(
            true_labels,
            predicted_labels,
            target_names=label_names,
            digits=4
        ))
        
        # Imprimir métricas principales
        print("\n" + "="*80)
        print("RESUMEN DE MÉTRICAS")
        print("="*80)
        print(f"Accuracy:          {metrics['test_accuracy']:.4f}")
        print(f"F1-Macro:          {metrics['test_f1_macro']:.4f}")
        print(f"F1-Weighted:       {metrics['test_f1_weighted']:.4f}")
        print(f"Precision-Macro:   {metrics['test_precision_macro']:.4f}")
        print(f"Recall-Macro:      {metrics['test_recall_macro']:.4f}")
        
        if label_names:
            print("\nMétricas por clase:")
            for label_name in label_names:
                f1_key = f"test_f1_{label_name}"
                if f1_key in metrics:
                    print(f"  {label_name:>3}: F1={metrics[f1_key]:.4f}, "
                          f"P={metrics[f'test_precision_{label_name}']:.4f}, "
                          f"R={metrics[f'test_recall_{label_name}']:.4f}")
        print("="*80 + "\n")
    
    return metrics, predicted_labels, true_labels


def plot_confusion_matrix(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    label_names: List[str],
    normalize: bool = True,
    title: str = "Matriz de Confusión",
    figsize: Tuple[int, int] = (8, 6),
    cmap: str = "Blues"
) -> plt.Figure:
    """
    Plotea matriz de confusión con seaborn.
    
    Args:
        true_labels: Labels verdaderos
        predicted_labels: Labels predichos
        label_names: Nombres de las clases
        normalize: Si normalizar por filas (mostrar proporciones)
        title: Título del plot
        figsize: Tamaño de figura (ancho, alto)
        cmap: Colormap de matplotlib
        
    Returns:
        Figura de matplotlib
    """
    # Calcular matriz de confusión
    cm = confusion_matrix(true_labels, predicted_labels)
    
    # Normalizar si se requiere
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        fmt = '.2%'
        vmin, vmax = 0, 1
    else:
        fmt = 'd'
        vmin, vmax = None, None
    
    # Crear figura
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plotear heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=label_names,
        yticklabels=label_names,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={'label': 'Proporción' if normalize else 'Count'},
        ax=ax
    )
    
    ax.set_xlabel('Predicción', fontsize=12)
    ax.set_ylabel('Verdadero', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_training_history(
    trainer,
    metrics: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> plt.Figure:
    """
    Plotea histórico de métricas durante el entrenamiento.
    
    Args:
        trainer: DLTrainer con epoch_metrics almacenados
        metrics: Lista de métricas a plotear (None para ["loss", "f1_macro"])
        figsize: Tamaño de figura
        
    Returns:
        Figura de matplotlib con subplots
    """
    if metrics is None:
        metrics = ["loss", "f1_macro"]
    
    # Extraer histórico
    if hasattr(trainer, 'epoch_metrics'):
        history = trainer.epoch_metrics
    else:
        # Intentar construir desde log_history
        history = []
        for log in trainer.state.log_history:
            if 'eval_loss' in log:
                history.append(log)
    
    if not history:
        print("No hay histórico de métricas disponible")
        return None
    
    # Crear subplots
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    epochs = range(1, len(history) + 1)
    
    for ax, metric in zip(axes, metrics):
        # Buscar claves de train y eval
        train_key = metric if metric in history[0] else None
        eval_key = f"eval_{metric}" if f"eval_{metric}" in history[0] else None
        
        # Plotear train
        if train_key:
            train_values = [h.get(train_key, np.nan) for h in history]
            ax.plot(epochs, train_values, 'o-', label=f'Train {metric}', linewidth=2, markersize=6)
        
        # Plotear eval
        if eval_key:
            eval_values = [h.get(eval_key, np.nan) for h in history]
            ax.plot(epochs, eval_values, 's-', label=f'Val {metric}', linewidth=2, markersize=6)
        
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
        ax.set_title(f'{metric.replace("_", " ").title()} por Epoch', fontsize=12, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(epochs)
    
    plt.tight_layout()
    return fig


def print_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    metrics_to_show: Optional[List[str]] = None
):
    """
    Imprime comparación de métricas entre múltiples modelos/experimentos.
    
    Args:
        metrics_dict: Dict de {nombre_modelo: {metrica: valor}}
        metrics_to_show: Lista de métricas a mostrar (None para todas)
    """
    if not metrics_dict:
        print("No hay métricas para comparar")
        return
    
    # Obtener todas las métricas disponibles
    all_metrics = set()
    for model_metrics in metrics_dict.values():
        all_metrics.update(model_metrics.keys())
    
    if metrics_to_show is None:
        metrics_to_show = sorted(all_metrics)
    
    # Imprimir header
    print("\n" + "="*100)
    print("COMPARACIÓN DE MÉTRICAS")
    print("="*100)
    
    # Calcular ancho de columnas
    model_col_width = max(len(name) for name in metrics_dict.keys()) + 2
    metric_col_width = max(len(m) for m in metrics_to_show) + 2
    
    # Imprimir tabla
    header = f"{'Métrica':<{metric_col_width}}"
    for model_name in metrics_dict.keys():
        header += f"{model_name:>{model_col_width}}"
    print(header)
    print("-" * 100)
    
    for metric in metrics_to_show:
        row = f"{metric:<{metric_col_width}}"
        for model_name, model_metrics in metrics_dict.items():
            value = model_metrics.get(metric, np.nan)
            if np.isnan(value):
                row += f"{'N/A':>{model_col_width}}"
            else:
                row += f"{value:>{model_col_width}.4f}"
        print(row)
    
    print("="*100 + "\n")


def save_metrics_to_file(
    metrics: Dict[str, float],
    filepath: str,
    model_name: str = "Model"
):
    """
    Guarda métricas a archivo de texto.
    
    Args:
        metrics: Dict con métricas
        filepath: Ruta del archivo a crear
        model_name: Nombre del modelo para el reporte
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"Métricas de Evaluación - {model_name}\n")
        f.write("=" * 80 + "\n\n")
        
        # Métricas principales
        main_metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro']
        f.write("Métricas Principales:\n")
        f.write("-" * 40 + "\n")
        for metric in main_metrics:
            # Buscar con o sin prefijo
            for key in metrics.keys():
                if key.endswith(metric):
                    f.write(f"{metric:>20}: {metrics[key]:.4f}\n")
                    break
        
        f.write("\n")
        
        # Métricas por clase
        f.write("Métricas por Clase:\n")
        f.write("-" * 40 + "\n")
        class_metrics = {k: v for k, v in metrics.items() if '_f1_' in k or '_precision_' in k or '_recall_' in k}
        for metric_name, value in sorted(class_metrics.items()):
            f.write(f"{metric_name:>30}: {value:.4f}\n")
    
    print(f"Métricas guardadas en: {filepath}")

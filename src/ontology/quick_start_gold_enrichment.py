#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick Start - Dataset Gold Enriquecido con Ontología v04.1
===========================================================

Script de ejemplo para usar el dataset Gold enriquecido con features ontológicas.
Demuestra cómo integrar características ontológicas con diferentes tipos de modelos:
- Machine Learning tradicional (TF-IDF + Logistic Regression)
- Deep Learning (preparación para embeddings)
- Análisis de activación y contribución de features

Dataset: data/gold/gold_enriched_ontology.parquet
Ontología: v04.1 (93 palabras, ventana ±5, mejora +10.82%)

Autor: Felipe Rosero
Fecha: 2025-11-12
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

# Ruta al dataset enriquecido (ajustar según ubicación del script)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_enriched_ontology.parquet"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Labels de sentimiento
LABEL_NAMES = {
    0: 'Negativo',
    1: 'Neutro', 
    2: 'Positivo'
}

# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def load_enriched_dataset(path: Path) -> pd.DataFrame:
    """
    Carga el dataset enriquecido y verifica su estructura.
    
    Returns:
        pd.DataFrame: Dataset con features ontológicas
    """
    print(f"📂 Cargando dataset desde: {path.name}")
    df = pd.read_parquet(path)
    
    # Verificar columnas requeridas
    required = ['id', 'titulo', 'texto', 'label', 'split']
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")
    
    print(f"   ✓ Posts: {len(df):,}")
    print(f"   ✓ Columnas totales: {len(df.columns)}")
    
    return df


def get_ontology_features(df: pd.DataFrame) -> list:
    """
    Extrae nombres de columnas de features ontológicas.
    
    Features ontológicas siguen el patrón: ont_*
    - ont_domain_*: Conceptos de dominio (IA, ML, Tecnología, etc.)
    - ont_sentiment_*: Polaridad contextual (positivo/negativo/neutral)
    - ont_emotion_*: Emociones detectadas
    - ont_modifier_*: Modificadores (intensificadores, negaciones)
    
    Returns:
        list: Nombres de columnas ontológicas
    """
    ont_cols = [col for col in df.columns if col.startswith('ont_')]
    return sorted(ont_cols)


def analyze_ontology_activation(df: pd.DataFrame, ont_cols: list):
    """
    Analiza la activación de features ontológicas en el dataset.
    """
    print("\n📊 ANÁLISIS DE ACTIVACIÓN ONTOLÓGICA")
    print("-" * 80)
    
    # Activación general
    total_values = len(df) * len(ont_cols)
    active_values = (df[ont_cols] != 0).sum().sum()
    activation_rate = 100 * active_values / total_values
    
    print(f"\n   Activación general:          {activation_rate:.2f}%")
    print(f"   Features ontológicas:        {len(ont_cols)}")
    print(f"   Posts con ontología:         {(df[ont_cols].abs().sum(axis=1) > 0).sum():,}")
    
    # Activación por tipo de feature
    print(f"\n   Activación por tipo:")
    for prefix in ['ont_domain_', 'ont_sentiment_', 'ont_emotion_', 'ont_modifier_']:
        type_cols = [c for c in ont_cols if c.startswith(prefix)]
        if type_cols:
            type_activation = (df[type_cols] != 0).sum().sum()
            type_total = len(df) * len(type_cols)
            type_rate = 100 * type_activation / type_total
            type_name = prefix.replace('ont_', '').replace('_', '')
            print(f"      • {type_name:15s}: {type_rate:6.2f}% ({len(type_cols):2d} features)")
    
    # Top 5 features más activas
    print(f"\n   Top 5 features más activas:")
    activation_counts = (df[ont_cols] != 0).sum().sort_values(ascending=False)
    for idx, (feat, count) in enumerate(activation_counts.head(5).items(), 1):
        pct = 100 * count / len(df)
        feat_display = feat.replace('ont_', '').replace('_', ' ').title()
        print(f"      {idx}. {feat_display:30s}: {count:4d} posts ({pct:5.1f}%)")


def prepare_splits(df: pd.DataFrame, use_predefined: bool = True):
    """
    Prepara los splits de datos.
    
    Args:
        df: DataFrame con el dataset
        use_predefined: Si True, usa splits predefinidos del dataset.
                       Si False, crea nuevos splits estratificados.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, train_idx, test_idx)
    """
    if use_predefined and 'split' in df.columns:
        print("\n🔧 Usando splits predefinidos del dataset...")
        train_idx = df[df['split'] == 'train'].index
        test_idx = df[df['split'] == 'test'].index
        
        X_train = df.loc[train_idx]
        X_test = df.loc[test_idx]
        y_train = df.loc[train_idx, 'label']
        y_test = df.loc[test_idx, 'label']
        
        print(f"   ✓ Train: {len(train_idx):,} posts")
        print(f"   ✓ Test:  {len(test_idx):,} posts")
        
    else:
        print("\n🔧 Creando nuevos splits estratificados...")
        train_idx, test_idx = train_test_split(
            df.index,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df['label']
        )
        
        X_train = df.loc[train_idx]
        X_test = df.loc[test_idx]
        y_train = df.loc[train_idx, 'label']
        y_test = df.loc[test_idx, 'label']
        
        print(f"   ✓ Train: {len(train_idx):,} posts ({100*(1-TEST_SIZE):.0f}%)")
        print(f"   ✓ Test:  {len(test_idx):,} posts ({100*TEST_SIZE:.0f}%)")
    
    # Distribución de labels
    print(f"\n   Distribución Train:")
    for label, name in LABEL_NAMES.items():
        count = (y_train == label).sum()
        pct = 100 * count / len(y_train)
        print(f"      • {name:10s}: {count:4d} ({pct:5.1f}%)")
    
    return X_train, X_test, y_train, y_test, train_idx, test_idx


def train_baseline_model(X_train, X_test, y_train, y_test):
    """
    Entrena modelo baseline (TF-IDF + Logistic Regression).
    
    Returns:
        tuple: (y_pred, f1_macro, vectorizer, classifier)
    """
    print("\n📊 MODELO BASELINE: TF-IDF + Logistic Regression")
    print("-" * 80)
    
    # Crear texto completo
    X_train_text = X_train['titulo'].fillna('') + ' ' + X_train['texto'].fillna('')
    X_test_text = X_test['titulo'].fillna('') + ' ' + X_test['texto'].fillna('')
    
    # Vectorización TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)
    
    print(f"\n   Features TF-IDF:             {X_train_tfidf.shape[1]:,}")
    
    # Clasificador
    clf = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight='balanced',
        solver='lbfgs',
        C=1.0
    )
    
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)
    
    # Métricas
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print(f"\n   F1-Macro:                    {f1_macro:.4f}")
    
    report = classification_report(
        y_test, y_pred,
        target_names=list(LABEL_NAMES.values()),
        output_dict=True,
        zero_division=0
    )
    
    print(f"\n   Por clase:")
    for label, name in LABEL_NAMES.items():
        metrics = report[name]
        print(f"      {name:10s}: P={metrics['precision']:.3f}  "
              f"R={metrics['recall']:.3f}  F1={metrics['f1-score']:.4f}")
    
    return y_pred, f1_macro, vectorizer, clf


def train_enriched_model(X_train, X_test, y_train, y_test, ont_cols: list):
    """
    Entrena modelo enriquecido (TF-IDF + Features Ontológicas).
    
    Returns:
        tuple: (y_pred, f1_macro, classifier)
    """
    print("\n📊 MODELO ENRIQUECIDO: TF-IDF + Ontología v04.1")
    print("-" * 80)
    
    # Crear texto completo
    X_train_text = X_train['titulo'].fillna('') + ' ' + X_train['texto'].fillna('')
    X_test_text = X_test['titulo'].fillna('') + ' ' + X_test['texto'].fillna('')
    
    # Vectorización TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)
    
    # Features ontológicas
    X_train_ont = X_train[ont_cols].values
    X_test_ont = X_test[ont_cols].values
    
    # Combinar features
    X_train_combined = hstack([X_train_tfidf, X_train_ont])
    X_test_combined = hstack([X_test_tfidf, X_test_ont])
    
    print(f"\n   Features TF-IDF:             {X_train_tfidf.shape[1]:,}")
    print(f"   Features Ontológicas:        {len(ont_cols)}")
    print(f"   Total features:              {X_train_combined.shape[1]:,}")
    
    # Clasificador
    clf = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight='balanced',
        solver='lbfgs',
        C=1.0
    )
    
    clf.fit(X_train_combined, y_train)
    y_pred = clf.predict(X_test_combined)
    
    # Métricas
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print(f"\n   F1-Macro:                    {f1_macro:.4f}")
    
    report = classification_report(
        y_test, y_pred,
        target_names=list(LABEL_NAMES.values()),
        output_dict=True,
        zero_division=0
    )
    
    print(f"\n   Por clase:")
    for label, name in LABEL_NAMES.items():
        metrics = report[name]
        print(f"      {name:10s}: P={metrics['precision']:.3f}  "
              f"R={metrics['recall']:.3f}  F1={metrics['f1-score']:.4f}")
    
    return y_pred, f1_macro, clf


def compare_models(f1_baseline: float, f1_enriched: float):
    """
    Compara performance de modelos baseline vs enriquecido.
    """
    print("\n" + "=" * 80)
    print("📈 COMPARACIÓN BASELINE vs ENRIQUECIDO")
    print("=" * 80)
    
    delta = f1_enriched - f1_baseline
    pct_improvement = 100 * delta / f1_baseline if f1_baseline > 0 else 0
    
    print(f"\n   Baseline (TF-IDF):           F1={f1_baseline:.4f}")
    print(f"   Enriquecido (TF-IDF+Ont):    F1={f1_enriched:.4f}")
    print(f"\n   Δ F1-Macro:                  {delta:+.4f} ({pct_improvement:+.2f}%)")
    
    if pct_improvement >= 10:
        print(f"   Estado:                      ✅ MEJORA SIGNIFICATIVA")
    elif pct_improvement >= 5:
        print(f"   Estado:                      ✅ MEJORA MODERADA")
    elif pct_improvement > 0:
        print(f"   Estado:                      ⚠️  MEJORA MARGINAL")
    else:
        print(f"   Estado:                      ❌ NO HAY MEJORA")


# ============================================================================
# MAIN - FLUJO PRINCIPAL
# ============================================================================

def main():
    """
    Flujo principal de ejemplo para usar dataset enriquecido.
    """
    print("=" * 80)
    print("🚀 QUICK START - DATASET GOLD ENRIQUECIDO v04.1")
    print("=" * 80)
    
    # 1. Cargar dataset
    df = load_enriched_dataset(DATASET_PATH)
    
    # 2. Extraer features ontológicas
    ont_cols = get_ontology_features(df)
    print(f"   ✓ Features ontológicas: {len(ont_cols)}")
    
    # 3. Analizar activación ontológica
    analyze_ontology_activation(df, ont_cols)
    
    # 4. Preparar splits (usar predefinidos o crear nuevos)
    X_train, X_test, y_train, y_test, train_idx, test_idx = prepare_splits(
        df, 
        use_predefined=True  # Cambiar a False para nuevos splits
    )
    
    # 5. Entrenar modelo baseline
    y_pred_base, f1_base, vec_base, clf_base = train_baseline_model(
        X_train, X_test, y_train, y_test
    )
    
    # 6. Entrenar modelo enriquecido
    y_pred_enr, f1_enr, clf_enr = train_enriched_model(
        X_train, X_test, y_train, y_test, ont_cols
    )
    
    # 7. Comparar modelos
    compare_models(f1_base, f1_enr)
    
    # 8. Matriz de confusión
    print("\n📋 MATRIZ DE CONFUSIÓN (Modelo Enriquecido):")
    cm = confusion_matrix(y_test, y_pred_enr)
    labels = ['Neg', 'Neu', 'Pos']
    
    print(f"\n          Predicho")
    print(f"        {labels[0]:>4s} {labels[1]:>4s} {labels[2]:>4s}")
    for i, label_name in enumerate(labels):
        print(f"Real  {label_name:>4s} {cm[i,0]:>4d} {cm[i,1]:>4d} {cm[i,2]:>4d}")
    
    print("\n" + "=" * 80)
    print("✅ EJEMPLO COMPLETADO")
    print("=" * 80)
    
    print("\n💡 PRÓXIMOS PASOS:")
    print("   1. Revisar Documents/Operations/USO_DATASET_ENRIQUECIDO.md")
    print("   2. Experimentar con diferentes configuraciones de modelo")
    print("   3. Probar con modelos Deep Learning (embeddings + ontología)")
    print("   4. Analizar importancia de features ontológicas específicas")
    print()


if __name__ == "__main__":
    main()

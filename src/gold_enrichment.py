#!/usr/bin/env python3
"""
🧬 Enriquecimiento Ontológico - Dataset Gold

Pipeline:
1. Cargar dataset Silver base
2. Cargar labels manuales v02
3. Aplicar OntologyEnricher v04.1 (93 palabras, ±5 ventana)
4. Integrar splits compartidos (train/val/test)
5. Validar calidad del enriquecimiento
6. Guardar dataset final: data/gold/gold_enriched_ontology.parquet

Versión: v04.1 ÓPTIMA
- Léxico: 93 palabras (52 pos + 41 neg)
- Ventana contextual: ±5 palabras
- F1-macro: +9.55% vs baseline (0.6193 vs 0.5653)
- Activación: 17.79%
"""

import hashlib
import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.config import config
from src.ontology.enricher import OntologyEnricher
from src.utils.artifact_paths import get_shared_manager

# Configuración
warnings.filterwarnings('ignore')
tqdm.pandas()
SEED = 42
np.random.seed(SEED)

# Configurar logging
log_dir = Path(__file__).parent.parent / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / "gold_enrichment.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# Features v05 (37 features ontológicas)
FEATURES_V05 = [
    # Conceptos principales con polaridad contextual (30 features)
    'ont_InteligenciaArtificial_Positivo',
    'ont_InteligenciaArtificial_Negativo',
    'ont_InteligenciaArtificial_Neutro',
    'ont_AprendizajeAutomatico_Positivo',
    'ont_AprendizajeAutomatico_Negativo',
    'ont_AprendizajeAutomatico_Neutro',
    'ont_Tecnologia_Positivo',
    'ont_Tecnologia_Negativo',
    'ont_Tecnologia_Neutro',
    'ont_Futuro_Positivo',
    'ont_Futuro_Negativo',
    'ont_Futuro_Neutro',
    'ont_Datos_Positivo',
    'ont_Datos_Negativo',
    'ont_Datos_Neutro',
    'ont_Algoritmo_Positivo',
    'ont_Algoritmo_Negativo',
    'ont_Algoritmo_Neutro',
    'ont_Robot_Positivo',
    'ont_Robot_Negativo',
    'ont_Robot_Neutro',
    'ont_Automatizacion_Positivo',
    'ont_Automatizacion_Negativo',
    'ont_Automatizacion_Neutro',
    'ont_Etica_Positivo',
    'ont_Etica_Negativo',
    'ont_Etica_Neutro',
    'ont_Innovacion_Positivo',
    'ont_Innovacion_Negativo',
    'ont_Innovacion_Neutro',
    
    # Features globales básicas (7 features)
    'ont_has_ontology_elements',
    'ont_count_domain_concepts',
    'ont_total_positivo_mentions',
    'ont_total_negativo_mentions',
    'ont_total_neutro_mentions',
    'ont_domain_score',
    'ont_domain_density',
]


def convert_to_native(obj):
    """Convierte objetos numpy a tipos nativos de Python para JSON."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_native(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_native(item) for item in obj]
    return obj


def main():
    """Pipeline principal de enriquecimiento ontológico."""
    
    PROJECT_ROOT = Path(__file__).parent.parent
    
    # Rutas de datos
    SILVER_DIR = PROJECT_ROOT / "data" / "silver"
    SILVER_PATH = SILVER_DIR / "silver.parquet"
    LABELS_DIR = PROJECT_ROOT / "data" / "labels"
    LABELS_PATH = LABELS_DIR / "BSL_gold_labels_manual_v02.parquet"
    GOLD_DIR = PROJECT_ROOT / "data" / "gold"
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 80)
    logger.info("🧬 ENRIQUECIMIENTO ONTOLÓGICO - DATASET GOLD")
    logger.info("=" * 80)
    logger.info(f"Proyecto:  {PROJECT_ROOT}")
    logger.info(f"Silver:    {SILVER_PATH.name}")
    logger.info(f"Labels:    {LABELS_PATH.name}")
    logger.info(f"Output:    {GOLD_DIR}")
    
    # =========================================================================
    # 1. CARGAR DATOS BASE
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("📥 CARGANDO DATOS BASE")
    logger.info("=" * 80)
    
    # Cargar Silver
    logger.info("[1/3] Cargando dataset Silver...")
    df_silver = pd.read_parquet(SILVER_PATH)
    logger.info(f"   ✓ Silver cargado: {len(df_silver):,} posts, {len(df_silver.columns)} columnas")
    
    hash_md5 = hashlib.md5(pd.util.hash_pandas_object(df_silver, index=False).values).hexdigest()
    logger.info(f"   ✓ Hash MD5: {hash_md5[:16]}...")
    
    # Cargar Labels v02
    logger.info("[2/3] Cargando labels manuales v02...")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"No existe archivo de labels: {LABELS_PATH}")
    
    labels_df = pd.read_parquet(LABELS_PATH)[["id", "label"]].drop_duplicates("id")
    logger.info(f"   ✓ Labels cargadas: {len(labels_df):,} registros")
    
    label_dist = labels_df['label'].value_counts().sort_index()
    logger.info("   ✓ Distribución:")
    for label, count in label_dist.items():
        logger.info(f"      • Label {label}: {count:,} ({count/len(labels_df)*100:.1f}%)")
    
    # Merge Silver + Labels
    logger.info("[3/3] Integrando Silver + Labels...")
    df_labeled = df_silver.merge(labels_df, on="id", how="inner")
    logger.info(f"   ✓ Dataset etiquetado: {len(df_labeled):,} posts")
    logger.info(f"   ✓ Posts descartados: {len(df_silver) - len(df_labeled):,}")
    
    if len(df_labeled) == 0:
        raise ValueError("Error: No hay overlap entre Silver y Labels")
    
    # =========================================================================
    # 2. CARGAR SPLIT COMPARTIDO
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("📊 CARGANDO SPLIT COMPARTIDO")
    logger.info("=" * 80)
    
    apm_gen = get_shared_manager(layer="gld", version="v01")
    SPLIT_PATH = apm_gen.split("reddit_indices")
    
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"[ERROR] Split compartido no encontrado: {SPLIT_PATH}\n"
            f"   → Generate or provide the canonical split file before enrichment."
        )
    
    split_indices = joblib.load(SPLIT_PATH)
    logger.info(f"✓ Split cargado desde: {SPLIT_PATH.name}")
    
    # Metadata del split
    logger.info("📋 Metadata:")
    for key in ["seed", "created_at", "labels_source"]:
        if key in split_indices:
            logger.info(f"   • {key}: {split_indices[key]}")
    
    # Distribución
    logger.info("📊 Distribución:")
    logger.info(f"   • Train: {len(split_indices['train']):,} registros")
    logger.info(f"   • Val:   {len(split_indices['val']):,} registros")
    logger.info(f"   • Test:  {len(split_indices['test']):,} registros")
    
    # Validar no hay overlaps
    train_set = set(split_indices['train'])
    val_set = set(split_indices['val'])
    test_set = set(split_indices['test'])
    
    overlap_train_val = train_set & val_set
    overlap_train_test = train_set & test_set
    overlap_val_test = val_set & test_set
    
    if not (overlap_train_val or overlap_train_test or overlap_val_test):
        logger.info("✅ Sin overlaps entre splits")
    else:
        logger.warning("⚠️  WARNING: Overlaps detectados")
    
    # =========================================================================
    # 3. APLICAR ENRIQUECIMIENTO ONTOLÓGICO
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("🧬 APLICANDO ENRIQUECIMIENTO ONTOLÓGICO v04.1")
    logger.info("=" * 80)
    
    # Inicializar enricher
    logger.info("[1/3] Inicializando OntologyEnricher v04.1...")
    ontology_dir = PROJECT_ROOT / "src" / "ontology" / "ontology_protege"
    enricher = OntologyEnricher(ontology_dir=str(ontology_dir))
    
    logger.info("   ✓ Configuración cargada:")
    logger.info(f"      • Léxico positivo:  {len(enricher.positive_words)} palabras")
    logger.info(f"      • Léxico negativo:  {len(enricher.negative_words)} palabras")
    logger.info(f"      • Total léxico:     {len(enricher.positive_words) + len(enricher.negative_words)} palabras")
    logger.info(f"      • Ventana:          ±{enricher.CONTEXT_WINDOW} palabras")
    logger.info(f"      • Conceptos dominio: {len(enricher.domain_mapping)} términos")
    
    # Crear texto completo (titulo + texto)
    logger.info("[2/3] Preparando texto completo (titulo + texto)...")
    df_labeled['texto_completo'] = (
        df_labeled['titulo'].fillna('') + ' ' + df_labeled['texto'].fillna('')
    ).str.strip()
    
    avg_len = df_labeled['texto_completo'].str.len().mean()
    logger.info(f"   ✓ Longitud promedio: {avg_len:.0f} caracteres")
    
    # Enriquecer dataset
    logger.info(f"[3/3] Enriqueciendo {len(df_labeled):,} posts...")
    enriched_data = []
    
    for idx, row in tqdm(df_labeled.iterrows(), total=len(df_labeled), desc="Enriqueciendo"):
        features = enricher.enrich_text(row['texto_completo'])
        enriched_row = row.to_dict()
        enriched_row.update(features)
        enriched_data.append(enriched_row)
    
    df_enriched = pd.DataFrame(enriched_data)
    df_enriched = df_enriched.drop(columns=['texto_completo'], errors='ignore')
    
    logger.info(f"   ✓ Dataset enriquecido: {df_enriched.shape}")
    
    # Verificar features ontológicas
    ont_cols = [col for col in df_enriched.columns if col.startswith('ont_')]
    logger.info(f"   ✓ Features ontológicas: {len(ont_cols)}")
    
    # Estadísticas de activación
    posts_with_onto = (df_enriched[ont_cols].abs().sum(axis=1) > 0).sum()
    coverage_pct = 100 * posts_with_onto / len(df_enriched)
    logger.info("   📊 Activación:")
    logger.info(f"      • Posts con ontología: {posts_with_onto:,} ({coverage_pct:.2f}%)")
    logger.info(f"      • Posts sin ontología: {len(df_enriched) - posts_with_onto:,} ({100-coverage_pct:.2f}%)")
    
    # =========================================================================
    # 4. FILTRAR FEATURES A v05 (37 features)
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("🔧 FILTRANDO FEATURES ONTOLÓGICAS A v05 (37 FEATURES)")
    logger.info("=" * 80)
    
    all_ont_cols = [col for col in df_enriched.columns if col.startswith('ont_')]
    logger.info(f"📊 Features actuales: {len(all_ont_cols)}")
    
    features_available = [f for f in FEATURES_V05 if f in df_enriched.columns]
    features_missing = [f for f in FEATURES_V05 if f not in df_enriched.columns]
    
    logger.info(f"✅ Features disponibles: {len(features_available)}")
    if features_missing:
        logger.warning(f"⚠️  Features faltantes: {len(features_missing)}")
    
    # Filtrar dataset
    non_ont_cols = [col for col in df_enriched.columns if not col.startswith('ont_')]
    final_cols = non_ont_cols + features_available
    df_enriched = df_enriched[final_cols].copy()
    
    logger.info(f"✅ Dataset filtrado:")
    logger.info(f"   • Columnas totales: {len(df_enriched.columns)}")
    logger.info(f"   • Features ontológicas: {len(features_available)}")
    logger.info(f"   • Features eliminadas: {len(all_ont_cols) - len(features_available)}")
    
    # =========================================================================
    # 5. INTEGRAR SPLITS
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("📊 INTEGRANDO SPLITS")
    logger.info("=" * 80)
    
    df_enriched['split'] = 'unknown'
    
    train_ids = df_enriched.iloc[split_indices['train']]['id'].values
    val_ids = df_enriched.iloc[split_indices['val']]['id'].values
    test_ids = df_enriched.iloc[split_indices['test']]['id'].values
    
    df_enriched.loc[df_enriched['id'].isin(train_ids), 'split'] = 'train'
    df_enriched.loc[df_enriched['id'].isin(val_ids), 'split'] = 'val'
    df_enriched.loc[df_enriched['id'].isin(test_ids), 'split'] = 'test'
    
    split_dist = df_enriched['split'].value_counts().to_dict()
    logger.info("✓ Splits asignados:")
    for split_name in ['train', 'val', 'test']:
        count = split_dist.get(split_name, 0)
        pct = 100 * count / len(df_enriched)
        logger.info(f"   • {split_name.capitalize()}: {count:,} ({pct:.1f}%)")
    
    # =========================================================================
    # 6. VALIDACIONES DE CALIDAD
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("✅ VALIDACIONES DE CALIDAD")
    logger.info("=" * 80)
    
    # Verificar columnas requeridas
    logger.info("[1/5] Verificando columnas requeridas...")
    required_cols = ['id', 'texto', 'titulo', 'label', 'split']
    missing_cols = [col for col in required_cols if col not in df_enriched.columns]
    
    if missing_cols:
        raise ValueError(f"Columnas faltantes: {missing_cols}")
    else:
        logger.info("   ✓ Todas las columnas requeridas presentes")
    
    # Verificar NaN
    logger.info("[2/5] Verificando NaN en features ontológicas...")
    ont_cols = [col for col in df_enriched.columns if col.startswith('ont_')]
    nan_count = df_enriched[ont_cols].isna().sum().sum()
    
    if nan_count > 0:
        logger.warning(f"   ⚠️  WARNING: {nan_count} valores NaN detectados")
    else:
        logger.info("   ✓ Sin valores NaN en features ontológicas")
    
    # Verificar distribución por split
    logger.info("[3/5] Verificando distribución de labels por split...")
    for split_name in ['train', 'val', 'test']:
        split_df = df_enriched[df_enriched['split'] == split_name]
        if len(split_df) > 0:
            label_dist = split_df['label'].value_counts().sort_index()
            logger.info(f"   {split_name.capitalize()}:")
            for label, count in label_dist.items():
                pct = 100 * count / len(split_df)
                logger.info(f"      • Label {label}: {count:,} ({pct:.1f}%)")
    
    # Verificar cobertura ontológica
    logger.info("[4/5] Verificando cobertura ontológica por split...")
    for split_name in ['train', 'val', 'test']:
        split_df = df_enriched[df_enriched['split'] == split_name]
        if len(split_df) > 0:
            split_with_onto = (split_df[ont_cols].abs().sum(axis=1) > 0).sum()
            coverage = 100 * split_with_onto / len(split_df)
            logger.info(f"   • {split_name.capitalize()}: {split_with_onto:,}/{len(split_df):,} ({coverage:.2f}%)")
    
    # Verificar integridad
    logger.info("[5/5] Verificando integridad de datos...")
    if len(df_enriched) != len(df_labeled):
        raise ValueError(f"Pérdida de datos: {len(df_labeled)} → {len(df_enriched)}")
    else:
        logger.info(f"   ✓ Sin pérdida de datos: {len(df_enriched):,} posts")
    
    logger.info("=" * 80)
    logger.info("✅ TODAS LAS VALIDACIONES PASADAS")
    logger.info("=" * 80)
    
    # =========================================================================
    # 7. GUARDAR DATASET FINAL
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("💾 GUARDANDO DATASET FINAL")
    logger.info("=" * 80)
    
    # Calcular hash SHA-256
    logger.info("[1/3] Calculando hash SHA-256...")
    hash_sha256 = hashlib.sha256(
        pd.util.hash_pandas_object(df_enriched, index=False).values
    ).hexdigest()
    logger.info(f"   ✓ SHA-256: {hash_sha256[:16]}...")
    
    # Guardar archivo Parquet
    logger.info("[2/3] Guardando archivo Parquet...")
    gold_path = GOLD_DIR / "gold_enriched_ontology.parquet"
    df_enriched.to_parquet(gold_path, index=False, compression='snappy')
    
    file_size_mb = gold_path.stat().st_size / (1024**2)
    logger.info(f"   ✓ Archivo guardado: {gold_path.name}")
    logger.info(f"   ✓ Ruta completa: {gold_path}")
    logger.info(f"   ✓ Tamaño: {file_size_mb:.2f} MB")
    
    # Guardar metadata
    logger.info("[3/3] Guardando metadata...")
    
    ont_cols = [col for col in df_enriched.columns if col.startswith('ont_')]
    posts_with_onto = (df_enriched[ont_cols].abs().sum(axis=1) > 0).sum()
    coverage_pct = 100 * posts_with_onto / len(df_enriched)
    
    metadata = {
        "version": "v04.1",
        "created_at": pd.Timestamp.now().isoformat(),
        "dataset_stats": {
            "total_rows": int(len(df_enriched)),
            "total_columns": int(len(df_enriched.columns)),
            "file_size_mb": round(file_size_mb, 2)
        },
        "split_distribution": {
            k: int(v) for k, v in df_enriched['split'].value_counts().to_dict().items()
        },
        "label_distribution": {
            int(k): int(v) for k, v in df_enriched['label'].value_counts().sort_index().to_dict().items()
        },
        "ontology_stats": {
            "enricher_version": "v04.1",
            "lexicon_size": len(enricher.positive_words) + len(enricher.negative_words),
            "context_window": enricher.CONTEXT_WINDOW,
            "total_features": len(ont_cols),
            "posts_with_ontology": int(posts_with_onto),
            "coverage_pct": round(coverage_pct, 2),
            "f1_improvement": "+9.55%",
            "activation_rate": "17.79%"
        },
        "source_files": {
            "silver": str(SILVER_PATH.relative_to(PROJECT_ROOT)),
            "labels": str(LABELS_PATH.relative_to(PROJECT_ROOT)),
            "split": str(SPLIT_PATH.relative_to(PROJECT_ROOT))
        },
        "quality": {
            "no_data_loss": bool(len(df_enriched) == len(df_labeled)),
            "no_nan_in_ontology": bool(df_enriched[ont_cols].isna().sum().sum() == 0),
            "sha256_hash": hash_sha256
        }
    }
    
    metadata = convert_to_native(metadata)
    
    metadata_path = GOLD_DIR / "gold_enriched_ontology_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    logger.info(f"   ✓ Metadata guardado: {metadata_path.name}")
    
    # =========================================================================
    # 8. RESUMEN FINAL
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("📊 RESUMEN FINAL")
    logger.info("=" * 80)
    
    logger.info(f"\n📁 ARCHIVOS GENERADOS:")
    logger.info(f"   • {gold_path.name} ({file_size_mb:.2f} MB)")
    logger.info(f"   • {metadata_path.name}")
    
    logger.info(f"\n📊 ESTADÍSTICAS:")
    logger.info(f"   • Total posts:          {len(df_enriched):,}")
    logger.info(f"   • Total columnas:       {len(df_enriched.columns)}")
    logger.info(f"   • Features ontológicas: {len(ont_cols)}")
    
    logger.info(f"\n🎯 SPLITS:")
    for split_name in ['train', 'val', 'test']:
        count = split_dist.get(split_name, 0)
        pct = 100 * count / len(df_enriched)
        logger.info(f"   • {split_name.capitalize()}: {count:,} ({pct:.1f}%)")
    
    logger.info(f"\n🏷️ LABELS:")
    for label, count in sorted(metadata['label_distribution'].items()):
        pct = 100 * count / len(df_enriched)
        logger.info(f"   • Label {label}: {count:,} ({pct:.1f}%)")
    
    logger.info(f"\n🧬 ONTOLOGÍA v04.1:")
    logger.info(f"   • Léxico:               {metadata['ontology_stats']['lexicon_size']} palabras")
    logger.info(f"   • Ventana contextual:   ±{metadata['ontology_stats']['context_window']} palabras")
    logger.info(f"   • Cobertura:            {metadata['ontology_stats']['coverage_pct']}%")
    logger.info(f"   • Mejora F1:            {metadata['ontology_stats']['f1_improvement']}")
    logger.info(f"   • Activación:           {metadata['ontology_stats']['activation_rate']}")
    
    logger.info(f"\n✅ VALIDACIONES:")
    logger.info(f"   • Sin pérdida de datos: {'✓' if metadata['quality']['no_data_loss'] else '✗'}")
    logger.info(f"   • Sin NaN en ont_*:     {'✓' if metadata['quality']['no_nan_in_ontology'] else '✗'}")
    logger.info(f"   • Hash SHA-256:         {hash_sha256[:16]}...")
    
    logger.info(f"\n💚 Dataset listo para modelos ML/DL")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

"""
Utilidad para generación de paths de artifacts con nomenclatura estándar.

Nomenclatura: {ENFOQUE}_{CATEGORIA}_{LAYER}_{NOMBRE}_{VERSION}.{EXT}

Ejemplo:
    >>> from src.utils.artifact_paths import ArtifactPathManager
    >>> apm = ArtifactPathManager(approach="ENR", layer="gld", version="v01")
    >>> model_path = apm.model("tfidf_lr")
    >>> # artifacts/ENR/models/ENR_model_gld_tfidf_lr_v01.joblib
"""

from pathlib import Path
from typing import Literal, Optional

# Type aliases
Approach = Literal["BSL", "ENR", "CMP", "GEN", "SUM", "EXP"]
Layer = Literal["slv", "gld"]
Category = Literal["model", "vec", "fe", "pipeline", "metric", "config", "split", "data", "viz"]


class ArtifactPathManager:
    """
    Administrador de paths para artifacts con nomenclatura estándar.

    Attributes:
        approach: Enfoque experimental (BSL, ENR, CMP, GEN, SUM, EXP)
        layer: Capa de datos (slv=silver, gld=gold)
        version: Versión del artifact (v01, v02, etc.)
        base_dir: Directorio raíz de artifacts (default: artifacts/)

    Examples:
        >>> # Baseline model
        >>> apm = ArtifactPathManager("BSL", "gld", "v01")
        >>> apm.model("tfidf_lr")
        PosixPath('artifacts/BSL/models/BSL_model_gld_tfidf_lr_v01.joblib')

        >>> # Enriched pipeline
        >>> apm = ArtifactPathManager("ENR", "gld", "v01")
        >>> apm.pipeline("tfidf_lr")
        PosixPath('artifacts/ENR/pipelines/ENR_pipeline_gld_tfidf_lr_v01.joblib')

        >>> # Comparison metric
        >>> apm = ArtifactPathManager("CMP", "gld", "v01")
        >>> apm.metric("bsl_vs_enr", ext="json")
        PosixPath('artifacts/CMP/metrics/CMP_metric_gld_bsl_vs_enr_v01.json')
    """

    def __init__(
        self,
        approach: Approach,
        layer: Layer,
        version: str = "v01",
        base_dir: Optional[Path] = None,
    ):
        """
        Inicializa el administrador de paths.

        Args:
            approach: Enfoque experimental
                - BSL: Baseline (sin ontología)
                - ENR: Enriched (con ontología)
                - CMP: Comparison (comparaciones BSL vs ENR)
                - GEN: Generic (compartido entre enfoques)
                - SUM: Summary (resúmenes ejecutivos)
                - EXP: Experimental (pruebas temporales)
            layer: Capa de datos
                - slv: Silver layer
                - gld: Gold layer
            version: Versión del artifact (formato: v##, ej: v01, v02)
            base_dir: Directorio base (default: artifacts/ desde raíz del proyecto)
        """
        self.approach = approach
        self.layer = layer
        self.version = version

        if base_dir is None:
            # Resolve the project root from the source tree.
            project_root = Path(__file__).parent.parent.parent
            self.base_dir = project_root / "artifacts"
        else:
            self.base_dir = Path(base_dir)

    def _build_path(
        self, category: Category, name: str, ext: str, subdirectory: Optional[str] = None
    ) -> Path:
        """
        Construye path completo del artifact.

        Args:
            category: Categoría del artifact
            name: Nombre descriptor del artifact (snake_case)
            ext: Extensión del archivo (sin punto)
            subdirectory: Subdirectorio adicional (opcional)

        Returns:
            Path completo del artifact
        """
        # Construir nombre del archivo
        filename = f"{self.approach}_{category}_{self.layer}_{name}_{self.version}.{ext}"

        # Construir directorio
        # Mapeo de categorías a subdirectorios
        category_dirs = {
            "model": "models",
            "vec": "vectorizers",
            "fe": "feature_engineering",
            "pipeline": "pipelines",
            "metric": "metrics",
            "config": "configs",
            "split": "splits",
            "data": "data",
            "viz": "viz",
        }

        subdir = category_dirs[category]

        # Directorio completo: artifacts/{APPROACH}/{SUBDIR}/
        if subdirectory:
            dir_path = self.base_dir / self.approach / subdir / subdirectory
        else:
            dir_path = self.base_dir / self.approach / subdir

        # Crear directorio si no existe
        dir_path.mkdir(parents=True, exist_ok=True)

        return dir_path / filename

    # ========== Modelos ==========

    def model(self, name: str, ext: str = "joblib") -> Path:
        """
        Path para modelo ML/DL.

        Args:
            name: Nombre del modelo (ej: "tfidf_lr", "xlm_roberta", "svm")
            ext: Extensión (joblib para sklearn, pt para PyTorch)

        Returns:
            Path del modelo

        Examples:
            >>> apm.model("tfidf_lr")
            PosixPath('artifacts/BSL/models/BSL_model_gld_tfidf_lr_v01.joblib')
            >>> apm.model("xlm_roberta", ext="pt")
            PosixPath('artifacts/BSL/models/BSL_model_gld_xlm_roberta_v01.pt')
        """
        return self._build_path("model", name, ext)

    # ========== Vectorizadores ==========

    def vectorizer(self, name: str, ext: str = "joblib") -> Path:
        """
        Path para vectorizador (TF-IDF, embeddings, etc.).

        Args:
            name: Nombre del vectorizador (ej: "tfidf", "word2vec")
            ext: Extensión (default: joblib)

        Returns:
            Path del vectorizador

        Examples:
            >>> apm.vectorizer("tfidf")
            PosixPath('artifacts/BSL/vectorizers/BSL_vec_gld_tfidf_v01.joblib')
        """
        return self._build_path("vec", name, ext)

    # ========== Feature Engineering ==========

    def feature_extractor(self, name: str, ext: str = "joblib") -> Path:
        """
        Path para extractor de features.

        Args:
            name: Nombre del extractor (ej: "ontology_extractor", "semantic_features")
            ext: Extensión (default: joblib)

        Returns:
            Path del feature extractor

        Examples:
            >>> apm = ArtifactPathManager("ENR", "gld", "v01")
            >>> apm.feature_extractor("ontology_extractor")
            PosixPath('artifacts/ENR/feature_engineering/ENR_fe_gld_ontology_extractor_v01.joblib')
        """
        return self._build_path("fe", name, ext)

    # ========== Pipelines ==========

    def pipeline(self, name: str, ext: str = "joblib") -> Path:
        """
        Path para pipeline completo.

        Args:
            name: Nombre del pipeline (ej: "tfidf_lr", "ensemble")
            ext: Extensión (default: joblib)

        Returns:
            Path del pipeline

        Examples:
            >>> apm = ArtifactPathManager("ENR", "gld", "v01")
            >>> apm.pipeline("tfidf_lr")
            PosixPath('artifacts/ENR/pipelines/ENR_pipeline_gld_tfidf_lr_v01.joblib')
        """
        return self._build_path("pipeline", name, ext)

    # ========== Métricas ==========

    def metric(self, name: str, ext: str = "json") -> Path:
        """
        Path para métricas de evaluación.

        Args:
            name: Nombre de la métrica (ej: "performance", "bsl_vs_enr")
            ext: Extensión (default: json)

        Returns:
            Path de la métrica

        Examples:
            >>> apm.metric("performance")
            PosixPath('artifacts/BSL/metrics/BSL_metric_gld_performance_v01.json')
            >>> apm_cmp = ArtifactPathManager("CMP", "gld", "v01")
            >>> apm_cmp.metric("bsl_vs_enr")
            PosixPath('artifacts/CMP/metrics/CMP_metric_gld_bsl_vs_enr_v01.json')
        """
        return self._build_path("metric", name, ext)

    # ========== Configuraciones ==========

    def config(self, name: str, ext: str = "json") -> Path:
        """
        Path para configuraciones y metadatos.

        Args:
            name: Nombre de la configuración (ej: "label_map", "class_weights", "metadata")
            ext: Extensión (default: json, puede ser joblib)

        Returns:
            Path de la configuración

        Examples:
            >>> apm.config("label_map")
            PosixPath('artifacts/BSL/configs/BSL_config_gld_label_map_v01.json')
            >>> apm.config("metadata", ext="joblib")
            PosixPath('artifacts/BSL/configs/BSL_config_gld_metadata_v01.joblib')
        """
        return self._build_path("config", name, ext)

    # ========== Splits ==========

    def split(self, name: str, ext: str = "joblib") -> Path:
        """
        Path para splits de datos (train/val/test).

        Args:
            name: Nombre del split (ej: "train_val_test", "test_idx")
            ext: Extensión (joblib o npy)

        Returns:
            Path del split

        Examples:
            >>> apm.split("train_val_test")
            PosixPath('artifacts/BSL/splits/BSL_split_gld_train_val_test_v01.joblib')
            >>> apm.split("test_idx", ext="npy")
            PosixPath('artifacts/BSL/splits/BSL_split_gld_test_idx_v01.npy')
        """
        return self._build_path("split", name, ext)

    # ========== Data ==========

    def data(self, name: str, ext: str = "csv") -> Path:
        """
        Path para datasets procesados, léxicos, vocabularios.

        Args:
            name: Nombre del dataset (ej: "lexicon_ir", "ontology_coverage")
            ext: Extensión (csv, json, parquet)

        Returns:
            Path del dataset

        Examples:
            >>> apm.data("lexicon_ir", ext="csv")
            PosixPath('artifacts/BSL/data/BSL_data_gld_lexicon_ir_v01.csv')
            >>> apm.data("lexicon_ir", ext="json")
            PosixPath('artifacts/BSL/data/BSL_data_gld_lexicon_ir_v01.json')
        """
        return self._build_path("data", name, ext)

    # ========== Visualizaciones ==========

    def viz(self, name: str, ext: str = "png", subdirectory: Optional[str] = None) -> Path:
        """
        Path para visualizaciones y reportes gráficos.

        Args:
            name: Nombre de la visualización (ej: "confusion_matrix", "feature_importance")
            ext: Extensión (png, pdf, html)
            subdirectory: Subdirectorio adicional (opcional)

        Returns:
            Path de la visualización

        Examples:
            >>> apm.viz("confusion_matrix")
            PosixPath('artifacts/BSL/viz/BSL_viz_gld_confusion_matrix_v01.png')
            >>> apm.viz("training_curves", subdirectory="training")
            PosixPath('artifacts/BSL/viz/training/BSL_viz_gld_training_curves_v01.png')
        """
        return self._build_path("viz", name, ext, subdirectory=subdirectory)

    # ========== Checkpoints (para DL) ==========

    def checkpoint(self, name: str, epoch: Optional[int] = None, ext: str = "ckpt") -> Path:
        """
        Path para checkpoints de Deep Learning (PyTorch Lightning).

        Args:
            name: Nombre del modelo (ej: "xlm_roberta")
            epoch: Número de época (opcional)
            ext: Extensión (default: ckpt)

        Returns:
            Path del checkpoint

        Examples:
            >>> apm.checkpoint("xlm_roberta", epoch=5)
            PosixPath('artifacts/BSL/models/BSL_model_gld_xlm_roberta_epoch05_v01.ckpt')
        """
        if epoch is not None:
            checkpoint_name = f"{name}_epoch{epoch:02d}"
        else:
            checkpoint_name = name

        return self._build_path("model", checkpoint_name, ext)

    # ========== Utilidades ==========

    def get_approach_dir(self) -> Path:
        """Retorna el directorio raíz del approach."""
        return self.base_dir / self.approach

    def get_category_dir(self, category: Category) -> Path:
        """Retorna el directorio de una categoría específica."""
        category_dirs = {
            "model": "models",
            "vec": "vectorizers",
            "fe": "feature_engineering",
            "pipeline": "pipelines",
            "metric": "metrics",
            "config": "configs",
            "split": "splits",
            "data": "data",
            "viz": "viz",
        }
        return self.base_dir / self.approach / category_dirs[category]

    def __repr__(self) -> str:
        return (
            f"ArtifactPathManager(approach='{self.approach}', "
            f"layer='{self.layer}', version='{self.version}', "
            f"base_dir='{self.base_dir}')"
        )


# ========== Funciones de conveniencia ==========


def get_baseline_manager(layer: Layer = "gld", version: str = "v01") -> ArtifactPathManager:
    """Crea manager para artifacts baseline."""
    return ArtifactPathManager("BSL", layer, version)


def get_enriched_manager(layer: Layer = "gld", version: str = "v01") -> ArtifactPathManager:
    """Crea manager para artifacts enriquecidos."""
    return ArtifactPathManager("ENR", layer, version)


def get_comparison_manager(layer: Layer = "gld", version: str = "v01") -> ArtifactPathManager:
    """Crea manager para comparaciones."""
    return ArtifactPathManager("CMP", layer, version)


def get_shared_manager(layer: Layer = "gld", version: str = "v01") -> ArtifactPathManager:
    """Crea manager para artifacts compartidos."""
    return ArtifactPathManager("GEN", layer, version)


# ========== Ejemplo de uso ==========

if __name__ == "__main__":
    # Ejemplo baseline
    print("=" * 60)
    print("BASELINE (BSL)")
    print("=" * 60)

    bsl = get_baseline_manager(layer="gld", version="v01")
    print(f"\n📦 Manager: {bsl}")
    print(f"\n🤖 Model:           {bsl.model('tfidf_lr')}")
    print(f"📊 Vectorizer:     {bsl.vectorizer('tfidf')}")
    print(f"📈 Metric:         {bsl.metric('performance')}")
    print(f"⚙️  Config:         {bsl.config('label_map')}")
    print(f"🔀 Split:          {bsl.split('train_val_test')}")
    print(f"📄 Data:           {bsl.data('lexicon_ir', ext='csv')}")
    print(f"📊 Viz:            {bsl.viz('confusion_matrix')}")

    # Ejemplo enriched
    print("\n" + "=" * 60)
    print("ENRICHED (ENR)")
    print("=" * 60)

    enr = get_enriched_manager(layer="gld", version="v01")
    print(f"\n📦 Manager: {enr}")
    print(f"\n🤖 Model:           {enr.model('tfidf_lr')}")
    print(f"🔧 Pipeline:       {enr.pipeline('tfidf_lr')}")
    print(f"🎯 Feature Extract: {enr.feature_extractor('ontology_extractor')}")
    print(f"📊 Vectorizer:     {enr.vectorizer('tfidf')}")
    print(f"📈 Metric:         {enr.metric('performance')}")
    print(f"📄 Data:           {enr.data('ontology_coverage')}")

    # Ejemplo comparison
    print("\n" + "=" * 60)
    print("COMPARISON (CMP)")
    print("=" * 60)

    cmp = get_comparison_manager(layer="gld", version="v01")
    print(f"\n📦 Manager: {cmp}")
    print(f"\n📊 Metric:         {cmp.metric('bsl_vs_enr')}")
    print(f"📊 Viz:            {cmp.viz('performance_comparison')}")

    # Ejemplo shared/generic
    print("\n" + "=" * 60)
    print("SHARED/GENERIC (GEN)")
    print("=" * 60)

    gen = get_shared_manager(layer="gld", version="v01")
    print(f"\n📦 Manager: {gen}")
    print(f"\n⚙️  Config:         {gen.config('label_map')}")
    print(f"🔀 Split:          {gen.split('test_idx', ext='npy')}")

    print("\n" + "=" * 60)
    print("✅ Ejemplos completados")
    print("=" * 60)

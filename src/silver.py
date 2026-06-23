import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from tqdm import tqdm

from .config import config

# typing imports no utilizados eliminados para cumplir flake8


# Configurar logging para guardar en archivo
log_dir = Path(__file__).parent.parent / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / "silver.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class SilverTransformer:
    """Transforma datos de Bronze a Silver con limpieza y renombrado a español"""

    def __init__(self):
        # Cargar esquemas
        with open(config.BRONZE_SCHEMA_PATH, "r") as f:
            self.bronze_schema = json.load(f)

        with open(config.SILVER_SCHEMA_PATH, "r") as f:
            self.silver_schema = json.load(f)

        # Mapeo de columnas inglés -> español
        self.column_mapping = {
            "id": "id",
            "title": "titulo",
            "selftext": "texto",
            "author": "autor",
            "author_fullname": "autor_nombre_completo",
            "author_premium": "autor_premium",
            "author_patreon_flair": "autor_patreon",
            "author_flair_text": "autor_flair_texto",
            "author_flair_css_class": "autor_flair_css",
            "author_flair_type": "autor_flair_tipo",
            "subreddit": "subreddit_nombre",
            "subreddit_id": "subreddit_id",
            "subreddit_name_prefixed": "subreddit_prefijado",
            "subreddit_type": "subreddit_tipo",
            "subreddit_subscribers": "subreddit_suscriptores",
            "created_utc": "fecha_creacion_utc",
            "created_ts": "fecha_creacion",
            "edited_bool": "editado",
            "edited_utc": "editado_fecha",
            "distinguished": "distinguido",
            "is_self": "es_texto",
            "over_18": "es_adulto",
            "spoiler": "es_spoiler",
            "locked": "esta_bloqueado",
            "archived": "archivado",
            "quarantine": "en_cuarentena",
            "stickied": "esta_fijado",
            "is_original_content": "es_original",
            "is_meta": "es_meta",
            "is_crosspostable": "es_compartible",
            "score": "puntaje",
            "ups": "votos_positivos",
            "downs": "votos_negativos",
            "upvote_ratio": "ratio_upvotes",
            "num_comments": "total_comentarios",
            "num_crossposts": "total_republicaciones",
            "view_count": "vistas",
            "visited": "visitado",
            "hide_score": "ocultar_puntaje",
            "send_replies": "enviar_respuestas",
            "can_mod_post": "puede_mod",
            "suggested_sort": "orden_sugerido",
            "domain": "dominio",
            "url": "url",
            "url_overridden_by_dest": "url_destino",
            "permalink": "enlace_permanente",
            "thumbnail": "miniatura",
            "thumbnail_height": "miniatura_alto",
            "thumbnail_width": "miniatura_ancho",
            "post_hint": "pista_contenido",
            "is_video": "es_video",
            "is_gallery": "es_galeria",
            "media_only": "solo_media",
            "media": "media_json",
            "secure_media": "media_segura_json",
            "media_embed": "media_embed_json",
            "secure_media_embed": "media_segura_embed_json",
            "preview": "previsualizacion_json",
            "gallery_data": "datos_galeria_json",
            "media_metadata": "metadatos_media_json",
            "link_flair_text": "flair_texto",
            "link_flair_css_class": "flair_css",
            "link_flair_type": "flair_tipo",
            "link_flair_richtext": "flair_richtext_json",
            "author_flair_richtext": "autor_flair_richtext_json",
            "crosspost_parent": "padre_republicacion",
            "crosspost_parent_list": "lista_republicaciones_json",
            "parent_whitelist_status": "estado_lista_blanca_padre",
            "whitelist_status": "estado_lista_blanca",
            "wls": "wls",
            "pwls": "pwls",
            "content_categories": "categorias_contenido_json",
            "discussion_type": "tipo_discusion",
            "treatment_tags": "etiquetas_tratamiento_json",
            "is_robot_indexable": "indexable_por_robot",
            "author_is_blocked": "autor_bloqueado",
            "awarders": "premiadores_json",
            "all_awardings": "premiaciones_json",
            "total_awards_received": "total_premios",
            "gilded": "gilded",
            "gildings": "gildings_json",
            "poll_data": "datos_encuesta_json",
        }

    def clean_text(self, text: str) -> str:
        """Limpia texto básico"""
        if not text or text.strip() == "" or text == "null":
            return ""

        # Convertir a lowercase
        text = text.lower()

        # Remover URLs simples
        text = re.sub(
            r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+",
            "",
            text,
        )

        # Remover mentions simples
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"/u/\w+", "", text)
        text = re.sub(r"u/\w+", "", text)

        # Limpiar espacios múltiples (corregir regex)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _handle_inconsistent_types(
        self, dfs: list[pl.DataFrame]
    ) -> tuple[list[pl.DataFrame], dict]:
        """Maneja tipos inconsistentes en columnas y retorna DataFrames ajustados."""
        all_columns = set(col for df in dfs for col in df.columns)
        column_types = {}
        type_conflicts = {}

        # Analizar tipos inconsistentes una sola vez
        for col in all_columns:
            types = set(df[col].dtype for df in dfs if col in df.columns)
            if len(types) > 1:
                type_conflicts[col] = types
                # Priorizar tipos en orden: String > Float64 > Int64 > Boolean > Null
                if pl.Utf8 in types:
                    column_types[col] = pl.Utf8
                elif pl.Float64 in types:
                    column_types[col] = pl.Float64
                elif pl.Int64 in types:
                    column_types[col] = pl.Int64
                elif pl.Boolean in types:
                    column_types[col] = pl.Boolean
                else:
                    column_types[col] = pl.Utf8
            else:
                column_types[col] = types.pop()

        # Log consolidado de conflictos de tipos (solo si hay muchos)
        if type_conflicts and len(type_conflicts) > 5:
            # Solo logear si hay conflictos significativos
            pass  # Silencioso para no saturar logs

        # Aplicar conversiones de tipo
        for i, df in enumerate(dfs):
            for col, target_dtype in column_types.items():
                if col in df.columns and df[col].dtype != target_dtype:
                    try:
                        if target_dtype == pl.Float64:
                            # Manejo especial para números con tipos inconsistentes
                            df = df.with_columns(
                                pl.when(pl.col(col).is_null())
                                .then(0.0)
                                .otherwise(
                                    pl.col(col)
                                    .cast(pl.Utf8)
                                    .str.replace_all(r"[^0-9.-]", "")
                                    .str.replace(r"^-", "-")
                                    .cast(pl.Float64, strict=False)
                                    .fill_null(0.0)
                                )
                                .alias(col)
                            )
                        elif target_dtype == pl.Int64:
                            df = df.with_columns(
                                pl.when(pl.col(col).is_null())
                                .then(0)
                                .otherwise(
                                    pl.col(col)
                                    .cast(pl.Utf8)
                                    .str.replace_all(r"[^0-9-]", "")
                                    .str.replace(r"^-", "-")
                                    .cast(pl.Int64, strict=False)
                                    .fill_null(0)
                                )
                                .alias(col)
                            )
                        else:
                            df = df.with_columns(
                                pl.col(col)
                                .cast(target_dtype, strict=False)
                                .fill_null("")
                                .alias(col)
                            )
                    except Exception as e:
                        logger.error(
                            f"Error convirtiendo tipo en columna '{col}' del archivo {i}: {e}"
                        )
                        # Fallback: convertir a string
                        df = df.with_columns(pl.col(col).cast(pl.Utf8, strict=False).alias(col))
            dfs[i] = df

        return dfs, column_types

    def transform_bronze_to_silver(self) -> None:
        """Transforma todos los archivos Bronze a Silver con procesamiento por lotes"""

        logger.info("Iniciando transformación Bronze -> Silver")

        # Leer todos los archivos Parquet de Bronze, incluyendo subdirectorios
        bronze_files = list(config.BRONZE_DIR.rglob("*.parquet"))

        if not bronze_files:
            logger.warning("No se encontraron archivos Bronze para procesar")
            return

        logger.info(f"Encontrados {len(bronze_files)} archivos Bronze para procesar")

        # OPTIMIZACION: Procesar en lotes para reducir uso de memoria
        BATCH_SIZE = 10  # Procesar 10 archivos a la vez
        file_batches = [
            bronze_files[i : i + BATCH_SIZE] for i in range(0, len(bronze_files), BATCH_SIZE)
        ]

        # Archivo temporal para ir acumulando resultados procesados
        temp_output = config.SILVER_DIR / "silver_temp.parquet"
        config.SILVER_DIR.mkdir(parents=True, exist_ok=True)

        # Variables para tracking de métricas
        total_records_processed = 0
        total_records_original = 0
        seen_ids = set()  # Para deduplicación eficiente
        subreddit_stats = {}
        min_date = None
        max_date = None
        extras_accumulated = []

        logger.info(f"Procesando {len(file_batches)} lotes de archivos...")

        # Procesar archivos en lotes con barra de progreso
        pbar = tqdm(total=len(file_batches), desc="Procesando lotes", unit="lote", ncols=100)

        for batch_idx, batch_files in enumerate(file_batches):
            # Log solo cada 100 lotes para no saturar
            if batch_idx % 100 == 0:
                pbar.set_postfix({"registros": f"{total_records_processed:,}"})

            # Leer archivos del lote actual
            dfs = []
            for file in batch_files:
                try:
                    df = pl.read_parquet(file)
                    if len(df) > 0:
                        dfs.append(df)
                except Exception as e:
                    if batch_idx % 100 == 0:  # Log solo cada 100 lotes
                        logger.error(f"Error leyendo archivo: {e}")
                    continue

            if not dfs:
                pbar.update(1)
                continue

            # Manejar tipos inconsistentes en el lote
            dfs, column_types = self._handle_inconsistent_types(dfs)

            # Extraer datos de 'extras' si existen (convertir a JSON string para evitar conflictos de schema)
            for df in dfs:
                if "extras" in df.columns:
                    # Convertir Struct a JSON string para evitar conflictos de schema
                    extras_df = df.select(["id", pl.col("extras").cast(pl.Utf8).alias("extras")])
                    extras_accumulated.append(extras_df)

            # Eliminar columna 'extras' antes de concatenar
            dfs = [df.drop("extras") if "extras" in df.columns else df for df in dfs]

            # Combinar archivos del lote
            batch_df = pl.concat(dfs, how="diagonal")
            total_records_original += len(batch_df)

            # 🔧 Deduplicar dentro del lote
            if "_ingest_ts" in batch_df.columns:
                batch_df = batch_df.sort("_ingest_ts", descending=True)

            # Deduplicar contra IDs ya vistos
            original_batch_size = len(batch_df)
            batch_df = batch_df.filter(~pl.col("id").is_in(list(seen_ids)))

            # Deduplicar dentro del lote mismo
            batch_df = batch_df.unique(subset=["id"], keep="first")

            # Actualizar IDs vistos
            seen_ids.update(batch_df["id"].to_list())

            dedup_in_batch = original_batch_size - len(batch_df)

            # Actualizar métricas de fecha
            if "created_utc" in batch_df.columns:
                try:
                    batch_min = batch_df.select(pl.col("created_utc").min()).to_numpy()[0][0]
                    batch_max = batch_df.select(pl.col("created_utc").max()).to_numpy()[0][0]
                    min_date = batch_min if min_date is None else min(min_date, batch_min)
                    max_date = batch_max if max_date is None else max(max_date, batch_max)
                except Exception:
                    pass

            # Actualizar estadísticas por subreddit
            if "subreddit" in batch_df.columns:
                batch_counts = batch_df.group_by("subreddit").agg(
                    pl.col("id").count().alias("count")
                )
                for row in batch_counts.iter_rows(named=True):
                    subreddit = row["subreddit"]
                    count = row["count"]
                    subreddit_stats[subreddit] = subreddit_stats.get(subreddit, 0) + count

            # Limpiar valores nulos
            batch_df = self._clean_nulls(batch_df)

            # Aplicar transformaciones (sin logs intermedios)
            batch_df = self._apply_transformations(batch_df, verbose=False)

            total_records_processed += len(batch_df)

            # Guardar lote procesado (append mode)
            if batch_idx == 0:
                # Primera escritura: crear archivo nuevo y guardar schema
                batch_df.write_parquet(temp_output)
                master_schema = batch_df.schema
            else:
                # Escrituras siguientes: alinear schema y append
                existing_df = pl.read_parquet(temp_output)

                # Asegurar que ambos DataFrames tengan las mismas columnas
                all_cols = set(existing_df.columns) | set(batch_df.columns)

                # Agregar columnas faltantes con valores por defecto
                for col in all_cols:
                    if col not in existing_df.columns:
                        # Determinar tipo desde batch_df
                        col_dtype = batch_df[col].dtype if col in batch_df.columns else pl.Utf8
                        if col_dtype in [pl.Float64, pl.Int64]:
                            existing_df = existing_df.with_columns(
                                pl.lit(0).cast(col_dtype).alias(col)
                            )
                        elif col_dtype == pl.Boolean:
                            existing_df = existing_df.with_columns(pl.lit(False).alias(col))
                        else:
                            existing_df = existing_df.with_columns(pl.lit("").alias(col))

                    if col not in batch_df.columns:
                        # Determinar tipo desde existing_df
                        col_dtype = (
                            existing_df[col].dtype if col in existing_df.columns else pl.Utf8
                        )
                        if col_dtype in [pl.Float64, pl.Int64]:
                            batch_df = batch_df.with_columns(pl.lit(0).cast(col_dtype).alias(col))
                        elif col_dtype == pl.Boolean:
                            batch_df = batch_df.with_columns(pl.lit(False).alias(col))
                        else:
                            batch_df = batch_df.with_columns(pl.lit("").alias(col))

                # Alinear tipos de columnas
                for col in all_cols:
                    existing_type = existing_df[col].dtype
                    batch_type = batch_df[col].dtype

                    if existing_type != batch_type:
                        # Convertir ambos a String si hay conflicto
                        if existing_type != pl.Utf8:
                            existing_df = existing_df.with_columns(pl.col(col).cast(pl.Utf8))
                        if batch_type != pl.Utf8:
                            batch_df = batch_df.with_columns(pl.col(col).cast(pl.Utf8))

                # Ordenar columnas de la misma manera
                batch_df = batch_df.select(existing_df.columns)

                # Concatenar y escribir
                combined = pl.concat([existing_df, batch_df], how="vertical")
                combined.write_parquet(temp_output)

            # Liberar memoria
            del dfs, batch_df

            # Actualizar barra de progreso
            pbar.update(1)
            pbar.set_postfix({"registros": f"{total_records_processed:,}"})

        # Cerrar barra de progreso de lotes
        pbar.close()

        # Re-agregar columna extras si fue preservada
        logger.info("Leyendo datos procesados...")
        final_df = pl.read_parquet(temp_output)

        if extras_accumulated:
            logger.info("Restaurando columna 'extras'...")
            if len(extras_accumulated) == 1:
                extras_combined = extras_accumulated[0]
            else:
                # Concatenar verticalmente (mismo schema ya que convertimos a string)
                extras_combined = pl.concat(extras_accumulated, how="vertical")

            # Deduplicar y hacer join
            extras_combined = extras_combined.unique(subset=["id"], keep="first")
            final_df = final_df.join(extras_combined, on="id", how="left")
            logger.info(f"Restaurados {len(extras_combined)} registros con 'extras'")

        # Escribir archivo final
        logger.info(f"Escribiendo archivo final: {total_records_processed:,} registros...")
        final_output = config.SILVER_DIR / "silver.parquet"

        final_df.write_parquet(final_output)
        logger.info("Escritura completada")

        # Eliminar archivo temporal
        if temp_output.exists():
            temp_output.unlink()

        # Generar resumen final
        logger.info("\n=== RESUMEN DE TRANSFORMACION BRONZE -> SILVER ===")
        logger.info(f"Archivos procesados: {len(bronze_files)}")
        logger.info(f"Total registros originales: {total_records_original:,}")
        logger.info(f"Registros unicos finales: {total_records_processed:,}")

        duplicates_removed = total_records_original - total_records_processed
        if duplicates_removed > 0:
            dup_percent = duplicates_removed / total_records_original * 100
            logger.info(f"Duplicados eliminados: {duplicates_removed:,} ({dup_percent:.2f}%)")

        # Rango de fechas
        if min_date and max_date:
            try:
                min_datetime = datetime.fromtimestamp(min_date, timezone.utc)
                max_datetime = datetime.fromtimestamp(max_date, timezone.utc)
                logger.info(f"Rango de fechas: {min_datetime} -> {max_datetime}")
            except Exception:
                pass

        # Distribución por subreddit
        logger.info("\nDistribucion por Subreddit:")
        sorted_stats = sorted(subreddit_stats.items(), key=lambda x: x[1], reverse=True)
        for subreddit, count in sorted_stats:
            percentage = count / total_records_processed * 100
            logger.info(f"  {subreddit}: {count:,} posts ({percentage:.1f}%)")

        logger.info(f"\nArchivo generado: {final_output}")
        logger.info("Transformacion Bronze -> Silver completada exitosamente")

    def _cast_null_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Convierte columnas con valores Null a tipos predeterminados"""
        for column in df.columns:
            if df[column].dtype == pl.Null:
                df = df.with_columns(pl.col(column).cast(pl.Utf8))
        return df

    def _clean_nulls(self, df: pl.DataFrame) -> pl.DataFrame:
        """Limpia valores nulos de manera eficiente"""
        for col in df.columns:
            col_dtype = df[col].dtype

            if col_dtype == pl.Null:
                df = df.with_columns(pl.col(col).cast(pl.Utf8).fill_null(""))
            elif col_dtype in [pl.Float64, pl.Int64]:
                fill_value = 0.0 if col_dtype == pl.Float64 else 0
                df = df.with_columns(pl.col(col).fill_null(fill_value))
            elif col_dtype == pl.Utf8:
                df = df.with_columns(pl.col(col).fill_null(""))
            elif col_dtype == pl.Boolean:
                df = df.with_columns(pl.col(col).fill_null(False))

        return df

    def _apply_transformations(self, df: pl.DataFrame, verbose: bool = True) -> pl.DataFrame:
        """Aplica todas las transformaciones de limpieza y renombrado"""

        # Convertir columnas con valores Null a tipos predeterminados
        df = self._cast_null_columns(df)

        # Aplicar limpieza de texto solo si las columnas existen
        text_transformations = []
        if "title" in df.columns:
            text_transformations.append(
                pl.col("title")
                .map_elements(self.clean_text, return_dtype=pl.String)
                .alias("titulo_limpio")
            )
        if "selftext" in df.columns:
            text_transformations.append(
                pl.col("selftext")
                .map_elements(self.clean_text, return_dtype=pl.String)
                .alias("texto_limpio")
            )

        if text_transformations:
            df = df.with_columns(text_transformations)

        # Convertir timestamps a datetime solo si la columna existe
        if "created_utc" in df.columns:
            try:
                df = df.with_columns(
                    [pl.from_epoch(pl.col("created_utc"), time_unit="s").alias("fecha_creacion_dt")]
                )
            except Exception as e:
                logger.warning(f"Error convirtiendo timestamp: {e}")

        # Renombrar columnas según mapeo
        rename_dict = {}
        for old_col, new_col in self.column_mapping.items():
            if old_col in df.columns:
                rename_dict[old_col] = new_col

        if rename_dict:
            df = df.rename(rename_dict)

        # Limpiar columna temporal de fecha
        if "fecha_creacion_dt" in df.columns:
            df = df.drop("fecha_creacion_dt")

        # Procesar timestamp correctamente según el tipo de columna disponible
        if "fecha_creacion_utc" in df.columns:
            try:
                # Si es float (timestamp Unix), convertir desde epoch
                if df["fecha_creacion_utc"].dtype == pl.Float64:
                    df = df.with_columns(
                        [
                            pl.from_epoch(pl.col("fecha_creacion_utc"), time_unit="s").alias(
                                "fecha_creacion"
                            )
                        ]
                    )
                # Si es string (formato ISO), parsear directamente
                elif df["fecha_creacion_utc"].dtype == pl.Utf8:
                    df = df.with_columns(
                        [pl.col("fecha_creacion_utc").str.to_datetime().alias("fecha_creacion")]
                    )
            except Exception:
                # Fallback: usar timestamp raw como string
                if "fecha_creacion_utc" in df.columns:
                    df = df.with_columns(
                        [pl.col("fecha_creacion_utc").cast(pl.Utf8).alias("fecha_creacion")]
                    )

        # Manejar columnas con valores Null específicas (después del renombrado)
        nullable_columns_mapping = {
            "editado_fecha": "NA",
            "distinguido": "NA",
            "vistas": "0",
            "datos_galeria_json": "{}",
            "padre_republicacion": "NA",
            "estado_lista_blanca_padre": "NA",
            "estado_lista_blanca": "NA",
            "datos_encuesta_json": "{}",
            "tipo_discusion": "NA",
        }

        for col, default_value in nullable_columns_mapping.items():
            if col in df.columns:
                if df[col].dtype in [pl.Int64, pl.Float64] and default_value.isdigit():
                    df = df.with_columns(pl.col(col).fill_null(int(default_value)))
                else:
                    df = df.with_columns(pl.col(col).fill_null(default_value).cast(pl.Utf8))

        return df


def main():
    """Función principal para ejecutar transformación Silver"""

    transformer = SilverTransformer()
    transformer.transform_bronze_to_silver()


if __name__ == "__main__":
    main()

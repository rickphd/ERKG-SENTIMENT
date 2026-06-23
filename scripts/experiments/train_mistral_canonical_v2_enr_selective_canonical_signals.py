"""
Mistral-7B ENR_SELECTIVE_CANONICAL_SIGNALS — controlled interface ablation.

Identico al script canonico v2 que produjo los resultados BSL/ENR verificados
(mismo Trainer, mismo loss path interno, mismos hiperparametros, misma llamada
`tokenizer=`). Los UNICOS cambios son:

  1. build_prompt: las mismas seis senales del ENR canonico, expresadas en
     lenguaje natural, con prompt BSL cuando ninguna senal esta activa.
  2. Condicion fija ENR_SELECTIVE_CANONICAL_SIGNALS y nombres de salida.
  3. Metadatos del experimento en el JSON de metricas.

NO contiene compute_loss manual, NI LOSS_SCALE, NI preflight de gradientes:
el entrenamiento canonico quedo verificado como sano en este mismo entorno
(transformers 5.11.0 / torch 2.5.1+cu121 / A100, corrida del 2026-06-11 con
loss inicial 2.05 y grad_norm 19.3).

Uso (desde la raiz del repo, contenedor reiniciado limpio):
    python scripts/train_mistral_canonical_v2_enr_selective_canonical_signals.py

Salidas:
    results/mistral/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_predictions.csv
    results/mistral/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_metrics.json
    results/mistral/models/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_v2/
"""

import argparse
import hashlib
import json
import os
import platform
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = ROOT / "data" / "gold" / "gold_enriched_ontology.parquet"
SPLIT_PATH = ROOT / "data" / "gold" / "GEN_split_gld_reddit_ids_v02.json"
PRED_DIR = ROOT / "results" / "mistral"
MODEL_DIR = ROOT / "results" / "mistral" / "models"

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4  # batch efectivo = 16
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4

CLASS_NAMES = ["Negative", "Neutral", "Positive"]
LABEL_MAP = {0: "NEGATIVO", 1: "NEUTRO", 2: "POSITIVO"}
REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

CONDITION = "ENR_SELECTIVE_CANONICAL_SIGNALS"

# ---------------------------------------------------------------------------
# PROMPTS — unico bloque modificado respecto al canonico
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE_BSL = """[INST] Analiza el sentimiento del siguiente post de Reddit sobre Inteligencia Artificial.

Clasifica el sentimiento como:
- NEGATIVO: Críticas, preocupaciones, miedos hacia la IA
- NEUTRO: Discusión técnica, preguntas, información objetiva
- POSITIVO: Entusiasmo, beneficios, optimismo sobre la IA

Post:
{text}

Sentimiento: [/INST] {label}"""

PROMPT_TEMPLATE_ENR_SELECTIVE = """[INST] Analiza el sentimiento del siguiente post de Reddit sobre Inteligencia Artificial.

Contexto semántico detectado por la ontología:
{semantic_context}

Usa este contexto solo como evidencia auxiliar. No clasifiques el post como POSITIVO o NEGATIVO únicamente porque aparece una señal ontológica. La etiqueta final debe depender del tono del post completo.

Post:
{text}

Clasifica el sentimiento como NEGATIVO, NEUTRO, o POSITIVO.

Sentimiento: [/INST] {label}"""

# Exactamente las mismas seis senales del prompt ENR canonico.
ENR_PROMPT_FEATURES = [
    "ont_InteligenciaArtificial_Positivo",
    "ont_InteligenciaArtificial_Negativo",
    "ont_AprendizajeAutomatico_Positivo",
    "ont_Tecnologia_Positivo",
    "ont_Futuro_Positivo",
    "ont_Datos_Positivo",
]

POSITIVE_CUES = [
    ("ont_InteligenciaArtificial_Positivo", "La ontología detecta una asociación positiva relacionada con inteligencia artificial."),
    ("ont_AprendizajeAutomatico_Positivo", "La ontología detecta una asociación positiva relacionada con aprendizaje automático."),
    ("ont_Tecnologia_Positivo", "La ontología detecta una asociación positiva relacionada con tecnología."),
    ("ont_Futuro_Positivo", "La ontología detecta una asociación positiva relacionada con futuro o progreso."),
    ("ont_Datos_Positivo", "La ontología detecta una asociación positiva relacionada con datos."),
]

NEGATIVE_CUES = [
    ("ont_InteligenciaArtificial_Negativo", "La ontología detecta una asociación negativa relacionada con inteligencia artificial."),
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def combine_text(row):
    titulo = str(row["titulo_limpio"]) if pd.notna(row["titulo_limpio"]) else ""
    texto = str(row["texto_limpio"]) if pd.notna(row["texto_limpio"]) else ""
    if texto.strip() == "":
        return titulo
    return f"{titulo}. {texto}"


def feature_values(row):
    return {f: int(row.get(f, 0) or 0) for f in ENR_PROMPT_FEATURES}


def enr_feature_sum(row):
    return sum(feature_values(row).values())


def build_semantic_context(vals):
    active_positive = [text for col, text in POSITIVE_CUES if vals[col] > 0]
    active_negative = [text for col, text in NEGATIVE_CUES if vals[col] > 0]
    lines = []
    if active_positive:
        lines.append("Señales ontológicas positivas detectadas:")
        lines.extend(f"- {cue}" for cue in active_positive)
    if active_negative:
        lines.append("Señales ontológicas negativas detectadas:")
        lines.extend(f"- {cue}" for cue in active_negative)
    return "\n".join(lines)


def build_prompt(row, condition, with_label=True):
    label = LABEL_MAP[row["label"]] if with_label else ""
    if condition != "ENR_SELECTIVE_CANONICAL_SIGNALS" or enr_feature_sum(row) == 0:
        p = PROMPT_TEMPLATE_BSL.format(text=row["text_combined"], label=label)
    else:
        vals = feature_values(row)
        p = PROMPT_TEMPLATE_ENR_SELECTIVE.format(
            text=row["text_combined"],
            semantic_context=build_semantic_context(vals),
            label=label,
        )
    return p if with_label else p.split("[/INST]")[0] + "[/INST]"


def load_splits():
    gold = pd.read_parquet(GOLD_PATH)
    split = json.load(open(SPLIT_PATH))
    parts = {}
    for name in ("train", "val", "test"):
        sub = gold.set_index("id").loc[split[name]].reset_index()
        sub["text_combined"] = sub.apply(combine_text, axis=1)
        sub["enr_feature_sum"] = sub.apply(enr_feature_sum, axis=1)
        sub["has_nonzero_enr_features"] = sub["enr_feature_sum"] > 0
        parts[name] = sub
    assert parts["test"]["label"].value_counts().sort_index().tolist() == [48, 119, 156]
    return parts


class MistralSentimentDataset(Dataset):
    """Causal LM con mascara -100 en la instruccion: solo se entrena la respuesta."""

    def __init__(self, prompts, tokenizer, max_length=MAX_LENGTH):
        self.prompts = list(prompts)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        parts = prompt.split("[/INST]")
        instruction = parts[0] + "[/INST]"
        response = parts[1].strip()

        inst = self.tokenizer(instruction, add_special_tokens=True,
                              truncation=True, max_length=self.max_length - 20)
        resp = self.tokenizer(" " + response, add_special_tokens=False,
                              truncation=True, max_length=20)

        input_ids = inst["input_ids"] + resp["input_ids"]
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(inst["input_ids"]) + resp["input_ids"]

        pad = self.max_length - len(input_ids)
        if pad > 0:
            input_ids += [self.tokenizer.pad_token_id] * pad
            attention_mask += [0] * pad
            labels += [-100] * pad
        else:
            input_ids = input_ids[: self.max_length]
            attention_mask = attention_mask[: self.max_length]
            labels = labels[: self.max_length]

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }


def parse_prediction(generated_text):
    up = generated_text.strip().upper()
    for token, lbl in (("NEGATIVO", 0), ("NEUTRO", 1), ("POSITIVO", 2)):
        if token in up:
            return lbl
    return 1  # fallback: majority neutral class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="Load data and render prompt summaries without training.")
    args = ap.parse_args()
    cond = CONDITION

    assert torch.cuda.is_available(), "Este script requiere GPU CUDA (QLoRA 4-bit)."
    set_seed()

    import transformers
    import peft
    import bitsandbytes
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, EarlyStoppingCallback,
                              Trainer, TrainingArguments)
    from peft import (LoraConfig, TaskType, get_peft_model,
                      prepare_model_for_kbit_training)

    parts = load_splits()
    for name in ("train", "val", "test"):
        parts[name]["prompt"] = parts[name].apply(
            lambda r: build_prompt(r, cond, with_label=True), axis=1)

    print("[data] split sizes:", {k: len(v) for k, v in parts.items()}, flush=True)
    print("[data] nonzero ENR rows:",
          {k: int(v["has_nonzero_enr_features"].sum()) for k, v in parts.items()}, flush=True)
    sample = parts["train"].sort_values("enr_feature_sum", ascending=False).iloc[0]
    print("[prompt sample con cues activos]\n",
          build_prompt(sample, cond, with_label=True)[:1200], flush=True)

    if args.smoke:
        print("[OK] smoke mode completed before training.", flush=True)
        return

    # --- 4-bit model + LoRA configuration ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True, padding_side="right", add_eos_token=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb_config, device_map="auto",
        trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.1, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = MistralSentimentDataset(parts["train"]["prompt"], tokenizer)
    val_ds = MistralSentimentDataset(parts["val"]["prompt"], tokenizer)

    out_dir = MODEL_DIR / f"Mistral_{cond}_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=True,
        tf32=True,
        seed=SEED,
        report_to="none",
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])

    print(f"\n=== Entrenando Mistral-7B {cond} (seed {SEED}) ===")
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(str(out_dir))

    # --- Inferencia: greedy decoding sobre test ---
    print("\n=== Inferencia en test (greedy, max_new_tokens=10) ===")
    model.eval()
    model.config.use_cache = True
    te = parts["test"]
    preds = []
    with torch.no_grad():
        for _, row in te.iterrows():
            inf_prompt = build_prompt(row, cond, with_label=False)
            inputs = tokenizer(inf_prompt, return_tensors="pt",
                               truncation=True, max_length=MAX_LENGTH).to(model.device)
            out = model.generate(**inputs, max_new_tokens=10, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
            gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                   skip_special_tokens=True)
            preds.append(parse_prediction(gen))
    y_true, y_pred = te["label"].values, np.array(preds)

    # --- Export (mismo formato del resto de modelos) ---
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred = te[["id"]].copy()
    pred["split"] = "test"
    pred["y_true"] = y_true
    pred["y_pred"] = y_pred
    pred["model"] = "Mistral"
    pred["condition"] = cond
    pred["enr_feature_sum"] = te["enr_feature_sum"].values
    pred["has_nonzero_enr_features"] = te["has_nonzero_enr_features"].values
    pred.to_csv(PRED_DIR / f"Mistral_{cond}_test_predictions.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    payload = {
        "model": "Mistral",
        "condition": cond,
        "test_size": int(len(y_true)),
        "class_order": CLASS_NAMES,
        "support": cm.sum(axis=1).tolist(),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
            output_dict=True, zero_division=0),
        "seed": SEED,
        "base_model": MODEL_NAME,
        "method": "QLoRA 4-bit (nf4, double quant, bf16) + LoRA r=16 alpha=32",
        "split_source": str(SPLIT_PATH.relative_to(ROOT)),
        "split_md5": hashlib.md5(SPLIT_PATH.read_bytes()).hexdigest(),
        "dataset": str(GOLD_PATH.relative_to(ROOT)),
        "prompt_features_enr": ENR_PROMPT_FEATURES,
        "prompt_design": ("selective natural-language ontology cues using the exact six "
                          "canonical ENR signals (5 positive, 1 negative); baseline prompt "
                          "when all six cues are zero"),
        "has_nonzero_enr_features_counts": {
            str(k): int(v)
            for k, v in pred["has_nonzero_enr_features"].value_counts().sort_index().to_dict().items()
        },
        "pipeline": ("scripts/train_mistral_canonical_v2_enr_selective_canonical_signals.py "
                     "(canonical protocol; canonical signal subset; semantic cues and BSL fallback)"),
        "created_at": datetime.now().isoformat(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "bitsandbytes": bitsandbytes.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    with open(PRED_DIR / f"Mistral_{cond}_test_metrics.json", "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Mistral {cond}: macro_f1={payload['macro_f1']:.4f} "
          f"acc={payload['accuracy']:.4f} support={payload['support']}")
    print(f"     Predicciones: {PRED_DIR / f'Mistral_{cond}_test_predictions.csv'}")
    print(f"     Metricas:     {PRED_DIR / f'Mistral_{cond}_test_metrics.json'}")


if __name__ == "__main__":
    main()

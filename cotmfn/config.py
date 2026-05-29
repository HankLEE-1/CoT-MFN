"""Centralized configuration for CoT-MFN pipeline stages."""

import os

# ── Shared ──────────────────────────────────────────────────────────────
CLIP_MODEL = "openai/clip-vit-base-patch32"
LANGUAGE_MODEL = "xlm-roberta-large"
NUM_LABELS = 2
SEED = 42

# ── Dataset Paths (relative to code/) ───────────────────────────────────
DATASET_PATHS = {
    "FHM": {
        "train_data": "../data_FHM/train_data_FHM.json",
        "val_data":   "../data_FHM/val_data_FHM.json",
        "test_data":  "../data_FHM/test_data_FHM.json",
        "image_dir":  "../data_FHM/FHM",
    },
    "MAMI": {
        "train_data": "../data_MAMI/train_data_MAMI.json",
        "val_data":   "../data_MAMI/val_data_MAMI.json",
        "test_data":  "../data_MAMI/test_data_MAMI.json",
        "image_dir":  "../data_MAMI/MAMI",
    },
    "HarmC": {
        "train_data": "../data_HarmC/train_data_harmc.json",
        "val_data":   "../data_HarmC/val_data_harmc.json",
        "test_data":  "../data_HarmC/test_data_harmc.json",
        "image_dir":  "../data_HarmC/HarmC",
    },
    "PrideMM": {
        "train_data": "../data_pride/train_data_pride.json",
        "val_data":   "../data_pride/val_data_pride.json",
        "test_data":  "../data_pride/test_data_pride.json",
        "image_dir":  "../data/img",
    },
}
DEFAULT_DATASET = os.environ.get("COTMFN_DATASET", "FHM")

QWEN_API_URL   = os.environ.get("COTMFN_API_URL",   "https://api.siliconflow.cn/v1/chat/completions")
QWEN_API_KEY   = os.environ.get("COTMFN_API_KEY",   "")
QWEN_API_MODEL = os.environ.get("COTMFN_API_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")

# ── Stage 2: CoT Generation ────────────────────────────────────────────
COT_CONFIG = {
    "clip_model":  os.environ.get("COTMFN_CLIP_MODEL",  CLIP_MODEL),
    "local_model": os.environ.get("COTMFN_LOCAL_MODEL",  "Qwen/Qwen2.5-VL-14B-Instruct"),
    "data_dir":    os.environ.get("COTMFN_DATA_DIR",    os.path.dirname(DATASET_PATHS[DEFAULT_DATASET]["train_data"])),
    "image_dir":   os.environ.get("COTMFN_IMAGE_DIR",   DATASET_PATHS[DEFAULT_DATASET]["image_dir"]),
}

# ── Stage 3: Training ────────────────────────────────────────────────────
TRAIN_CONFIG = {
    "lr": 1e-5,
    "weight_decay": 0.2,
    "warmup_ratio": 0.15,
    "freeze_vision": True,
    "freeze_text_backbone": True,
    "unfreeze_last_n_layers": 2,
    "batch_size": 8,
    "gradient_accumulation_steps": 2,
    "epochs": 10,
    "early_stop_patience": 4,
    "label_smoothing": 0.15,
    "dropout": 0.3,
    "use_img_aug": True,
    "scheduler": "cosine",
    "max_len": 512,
    "seed": SEED,
    "save_model_name": os.environ.get("COTMFN_SAVE_MODEL_NAME", f"data_{DEFAULT_DATASET}_CoTMFN.pth"),
    "dataset": DEFAULT_DATASET,
    "do_train": True,
}

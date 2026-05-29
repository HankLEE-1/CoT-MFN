#!/usr/bin/env python3
"""Stage 3 — Train the CoT-MFN classifier."""

import json
import math
import os
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from sklearn import metrics
from tqdm import tqdm
from transformers import (
    AdamW,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
    XLMRobertaModel,
    get_cosine_schedule_with_warmup,
)

from cotmfn.config import (
    CLIP_MODEL, DATASET_PATHS, LANGUAGE_MODEL, NUM_LABELS, TRAIN_CONFIG,
)
from cotmfn.dataset import Collator, MemeDataset
from cotmfn.model import CoTMFN
from cotmfn.utils import format_time, load_json, save_json, set_seed, setup_logger

# ── resolve paths ────────────────────────────────────────────────────────
CFG = TRAIN_CONFIG.copy()
_ds = DATASET_PATHS[CFG["dataset"]]
CFG.update({k: _ds[k] for k in ("train_data", "val_data",
                                  "test_data", "image_dir")})

set_seed(CFG["seed"])
device = "cuda:0" if torch.cuda.is_available() else "cpu"

model_save_path = os.path.join("trained_models", CFG["save_model_name"])
logger = setup_logger(
    __name__,
    log_file=f'log_{CFG["dataset"]}_CoTMFN.txt',
)


# ── evaluation ───────────────────────────────────────────────────────────

def evaluation(model, dl, epoch, val=True, save=False):
    logger.info("Running %s ...", "Validation" if val else "Test")
    t0 = time.time()
    model.eval()
    preds, golds, probs = [], [], []

    for batch in tqdm(dl, desc="Eval"):
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        img   = batch["pixel_value"].to(device)
        tti   = batch["token_type_ids"].to(device)
        lbl   = batch["labels"].to(device)
        om    = batch["ocr_mask"].to(device)
        cm    = batch["cot_mask"].to(device)

        with torch.no_grad():
            logits = model(ids, mask, img, tti, ocr_mask=om, cot_mask=cm)
            preds.extend(logits.argmax(-1).cpu().numpy())
            probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
            golds.extend(lbl.cpu().numpy())

    acc   = round(metrics.accuracy_score(golds, preds) * 100, 2)
    f1    = round(metrics.f1_score(golds, preds, average="macro") * 100, 2)
    try:
        auroc = round(metrics.roc_auc_score(golds, probs) * 100, 2)
    except Exception:
        auroc = 0.0

    rec = {"Epoch": epoch + 1, "F1": f1, "Acc": acc, "AUROC": auroc}
    logger.info("  %s", rec)

    if save:
        save_json(f'{CFG["save_model_name"]}_test_result.json',
                  [[int(p), int(g)] for p, g in zip(preds, golds)])
    logger.info("  Time: %s", format_time(time.time() - t0))
    return rec


# ── training ─────────────────────────────────────────────────────────────

def train():
    tokenizer = AutoTokenizer.from_pretrained(LANGUAGE_MODEL)
    processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
    bert = XLMRobertaModel.from_pretrained(LANGUAGE_MODEL)
    vit  = CLIPVisionModel.from_pretrained(CLIP_MODEL)

    # Freeze vision
    if CFG["freeze_vision"]:
        logger.info("Freezing CLIP Vision Model ...")
        for p in vit.parameters():
            p.requires_grad = False

    model = CoTMFN(vit, bert, NUM_LABELS, dropout=CFG["dropout"])
    model.to(device)

    # Freeze text backbone (lower layers)
    if CFG["freeze_text_backbone"]:
        logger.info("Freezing XLM-R backbone (lower layers) ...")
        for p in model.bert.parameters():
            p.requires_grad = False
        if hasattr(model.bert, "pooler") and model.bert.pooler is not None:
            for p in model.bert.pooler.parameters():
                p.requires_grad = True
        n = CFG["unfreeze_last_n_layers"]
        if n > 0:
            for layer in model.bert.encoder.layer[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        logger.info("  >> Last %d layers of XLM-R are trainable.", n)

    # Data
    logger.info("Loading datasets ...")
    img_dir = CFG["image_dir"]
    try:
        train_ds = MemeDataset(CFG["train_data"], processor, tokenizer,
                               img_dir, CFG["max_len"], "train", CFG["use_img_aug"])
        val_ds   = MemeDataset(CFG["val_data"], processor, tokenizer,
                               img_dir, CFG["max_len"], "val", False)
        test_ds  = MemeDataset(CFG["test_data"], processor, tokenizer,
                               img_dir, CFG["max_len"], "test", False)
    except Exception as e:
        logger.error("Dataset load error: %s", e)
        return

    coll     = Collator(tokenizer)
    train_dl = DataLoader(train_ds, sampler=RandomSampler(train_ds),
                          batch_size=CFG["batch_size"], collate_fn=coll)
    val_dl   = DataLoader(val_ds, sampler=SequentialSampler(val_ds),
                          batch_size=CFG["batch_size"], collate_fn=coll)
    test_dl  = DataLoader(test_ds, sampler=SequentialSampler(test_ds),
                          batch_size=CFG["batch_size"], collate_fn=coll)

    # Optimizer / scheduler
    grad_steps  = CFG["gradient_accumulation_steps"]
    total_steps = math.ceil(len(train_dl) / grad_steps) * CFG["epochs"]
    optimizer   = AdamW(model.parameters(), lr=CFG["lr"],
                        weight_decay=CFG["weight_decay"], eps=1e-8)
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * CFG["warmup_ratio"]), total_steps)

    loss_fn  = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    best_val = {"F1": -1}
    patience = 0
    t_all    = time.time()

    if CFG["do_train"]:
        for epoch in range(CFG["epochs"]):
            logger.info("\n======== Epoch %d / %d ========",
                        epoch + 1, CFG["epochs"])
            model.train()
            total_loss = 0
            t0 = time.time()
            optimizer.zero_grad()

            for step, batch in enumerate(tqdm(train_dl, desc="Train")):
                ids  = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                img  = batch["pixel_value"].to(device)
                lbl  = batch["labels"].to(device)
                tti  = batch["token_type_ids"].to(device)
                om   = batch["ocr_mask"].to(device)
                cm   = batch["cot_mask"].to(device)

                if torch.isnan(img).any():
                    continue

                logits = model(ids, mask, img, tti, ocr_mask=om, cot_mask=cm)
                loss   = loss_fn(logits, lbl.long())
                total_loss += loss.item()
                (loss / grad_steps).backward()

                if (step + 1) % grad_steps == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            logger.info("  Avg loss: %.2f | Time: %s",
                        total_loss / len(train_dl),
                        format_time(time.time() - t0))

            val_rec = evaluation(model, val_dl, epoch)
            if val_rec["F1"] > best_val["F1"]:
                best_val = val_rec
                patience = 0
                os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
                torch.save(model.state_dict(), model_save_path)
                logger.info("  >> Saved best model")
            else:
                patience += 1
                if patience >= CFG["early_stop_patience"]:
                    logger.info("  >> Early stopping")
                    break

    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
    test_rec = evaluation(model, test_dl, 0, val=False, save=True)

    f1_log = {"Config": CFG, "Best Val": best_val, "Test": test_rec}
    os.makedirs("f1_log", exist_ok=True)
    with open(f'f1_log/log_{CFG["dataset"]}_CoTMFN.txt', "a") as f:
        json.dump(f1_log, f)
        f.write("\n")
    logger.info("Done. Total time: %s", format_time(time.time() - t_all))


if __name__ == "__main__":
    train()

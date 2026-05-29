"""Data loading, collation, and augmentation for CoT-MFN training."""

import os

import torch
from PIL import Image, ImageFile
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

from .utils import load_json

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── Image augmentation (training only) ──────────────────────────────────

TRAIN_AUG = T.Compose([
    T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.75, 1.333),
                        interpolation=InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(0.5),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    T.RandomGrayscale(0.05),
])


# ── Collator ────────────────────────────────────────────────────────────

class Collator:
    """Dynamic-padding collator that also builds OCR / CoT binary masks."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        max_len = max(len(b[0]) for b in batch)
        input_ids, att_masks, ttids = [], [], []
        ocr_masks, cot_masks = [], []

        for ids, att, _pv, _lbl, ocr_rng, cot_rng, tti in batch:
            pad = max_len - len(ids)
            input_ids.append(ids + [self.tokenizer.pad_token_id] * pad)
            att_masks.append(att + [0] * pad)
            ttids.append(tti + [0] * pad)

            total = len(ids) + pad
            om, cm = [0] * total, [0] * total
            if ocr_rng:
                for i in range(ocr_rng[0], min(ocr_rng[1], total)):
                    om[i] = 1
            if cot_rng:
                for i in range(cot_rng[0], min(cot_rng[1], total)):
                    cm[i] = 1
            ocr_masks.append(om)
            cot_masks.append(cm)

        return {
            "input_ids":      torch.tensor(input_ids),
            "attention_mask":  torch.tensor(att_masks),
            "pixel_value":     torch.stack([b[2] for b in batch]).squeeze(1),
            "labels":          torch.tensor([b[3] for b in batch]),
            "token_type_ids":  torch.tensor(ttids),
            "ocr_mask":        torch.tensor(ocr_masks),
            "cot_mask":        torch.tensor(cot_masks),
        }


# ── Dataset ─────────────────────────────────────────────────────────────

class MemeDataset(torch.utils.data.Dataset):
    """Loads CoT-enriched JSON and builds ``[CLS] OCR [SEP] CoT [SEP]``
    token sequences together with CLIP pixel values."""

    def __init__(self, path, processor, tokenizer, image_dir,
                 max_len=512, usage="train", use_aug=True):
        self.data      = load_json(path)
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_dir = image_dir
        self.max_len   = max_len
        self.usage     = usage
        self.use_aug   = use_aug

    def __len__(self):
        return len(self.data)

    # ── helpers ──────────────────────────────────────────────────────
    def _tok(self, text: str, max_tok: int = 100):
        toks = self.tokenizer.tokenize(text)[:max_tok]
        return self.tokenizer.convert_tokens_to_ids(toks)

    # ── main ─────────────────────────────────────────────────────────
    def __getitem__(self, idx):
        item  = self.data[idx]
        label = int(item.get("label", item.get("metaphor occurrence", 0)))

        # Image
        try:
            img = Image.open(
                os.path.join(self.image_dir, item["file_name"])).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color="black")
        if self.usage == "train" and self.use_aug:
            try:
                img = TRAIN_AUG(img)
            except Exception:
                pass
        pv = self.processor(images=img, return_tensors="pt")["pixel_values"]
        img.close()

        # Token sequence
        ocr_ids  = self._tok(item["text"], 100)
        vis_ids  = self._tok(str(item.get("visual_elements", "")) or "None", 50)
        ctx_ids  = self._tok(str(item.get("context", ""))         or "None", 90)
        mech_ids = self._tok(str(item.get("mechanism", ""))       or "None", 100)
        sum_ids  = self._tok(str(item.get("summary", ""))         or "None", 60)

        sep = self.tokenizer.sep_token_id
        ids = [self.tokenizer.cls_token_id]

        s_ocr = len(ids)
        ids  += ocr_ids
        e_ocr = len(ids)
        ids  += [sep]

        s_cot = len(ids)
        ids  += vis_ids + [sep] + ctx_ids + [sep] + mech_ids + [sep] + sum_ids
        e_cot = len(ids)
        ids  += [sep]

        # Truncation
        if len(ids) > self.max_len:
            ids     = ids[:self.max_len]
            ids[-1] = sep
            e_ocr   = min(e_ocr, self.max_len)
            if s_ocr >= self.max_len:
                s_ocr = e_ocr = 0
            if s_cot >= self.max_len:
                s_cot = e_cot = 0
            else:
                e_cot = min(e_cot, self.max_len)

        att = [1] * len(ids)
        tti = [0] * len(ids)
        ocr_rng = (s_ocr, e_ocr) if s_ocr < e_ocr else None
        cot_rng = (s_cot, e_cot) if s_cot < e_cot else None
        return ids, att, pv, label, ocr_rng, cot_rng, tti

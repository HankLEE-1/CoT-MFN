"""CoT-MFN model: dual-stream encoder with gated cross-modal fusion."""

import torch
from torch import nn

from .modules import (
    IntraModalAlignment,
    CrossModalCoAttention,
    DynamicGatedFusion,
)


class CoTMFN(nn.Module):
    """XLM-RoBERTa (text) + CLIP-ViT (vision) with three interaction stages:
    Intra-Modal Alignment → Cross-Modal Co-Attention → Dynamic Gated Fusion.
    """

    def __init__(self, vit, bert, num_labels: int = 2, dropout: float = 0.3):
        super().__init__()
        self.vit  = vit
        self.bert = bert

        self.img_dim    = vit.config.hidden_size     # 768  (CLIP ViT-B/32)
        self.txt_dim    = bert.config.hidden_size     # 1024 (XLM-R Large)
        self.hidden_dim = 1024

        # Module 1
        self.intra_align = IntraModalAlignment(self.txt_dim, dropout=dropout)

        # Module 2
        self.cross_attn = CrossModalCoAttention(
            self.txt_dim, self.img_dim, self.hidden_dim, dropout=dropout)

        # CLS projections for Module 3
        self.v_cls_proj = nn.Linear(self.img_dim, self.hidden_dim)
        self.t_cls_proj = nn.Linear(self.txt_dim, self.hidden_dim)

        # Module 3
        self.fusion = DynamicGatedFusion(
            self.hidden_dim, num_labels, dropout=dropout)

    # -----------------------------------------------------------------
    def forward(self, input_ids, attention_mask, pixel_values,
                token_type_ids, ocr_mask=None, cot_mask=None):

        # Encode text (XLM-R)
        txt_out  = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        txt_seq  = txt_out.last_hidden_state   # [B, L, 1024]
        t_cls    = txt_out.pooler_output        # [B, 1024]

        # Encode vision (CLIP ViT, frozen)
        img_out  = self.vit(pixel_values=pixel_values)
        img_seq  = img_out.last_hidden_state   # [B, 50, 768]
        v_cls    = img_out.pooler_output        # [B, 768]

        # Module 1: intra-modal alignment  (OCR refined by CoT)
        f_text = self.intra_align(txt_seq, txt_seq,
                                  t_mask=ocr_mask, c_mask=cot_mask)

        # Module 2: bidirectional cross-attention
        img_mask = torch.ones(img_seq.shape[:2], device=img_seq.device)
        h_vt, h_tv = self.cross_attn(f_text, img_seq,
                                      txt_mask=ocr_mask, img_mask=img_mask)

        # Module 3: gated fusion + classification
        return self.fusion(
            h_vt, h_tv,
            self.t_cls_proj(t_cls),
            self.v_cls_proj(v_cls),
            t_mask=ocr_mask,
            i_mask=img_mask,
        )

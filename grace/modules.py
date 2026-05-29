"""Neural-network sub-modules for CoT-MFN.

Module 1 – IntraModalAlignment   : OCR ↔ CoT affinity attention
Module 2 – CrossModalCoAttention : bidirectional text ↔ image attention
Module 3 – DynamicGatedFusion    : similarity-guided gating + classifier
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


# ── Helpers ──────────────────────────────────────────────────────────────

def _masked_mean(seq: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    if mask is not None:
        m = mask.unsqueeze(-1).float()
        return torch.sum(seq * m, dim=1) / m.sum(dim=1).clamp(min=1e-9)
    return seq.mean(dim=1)


# ── Module 1 ─────────────────────────────────────────────────────────────

class IntraModalAlignment(nn.Module):
    r"""Refine OCR text features using CoT context via affinity attention.

    .. math::
        A       &= \mathrm{softmax}(T \, C^\top / \sqrt{d}) \\
        F_{text}&= \mathrm{LN}(A \cdot C + T)
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.scale = math.sqrt(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, t_feat, c_feat, t_mask=None, c_mask=None):
        scores = torch.matmul(t_feat, c_feat.transpose(-1, -2)) / self.scale
        if c_mask is not None:
            scores = scores.masked_fill(c_mask.unsqueeze(1).float() == 0, -1e9)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return self.layer_norm(torch.matmul(attn, c_feat) + t_feat)


# ── Module 2 ─────────────────────────────────────────────────────────────

class CrossModalCoAttention(nn.Module):
    r"""Bidirectional cross-attention between refined text and vision.

    .. math::
        H_{vt} &= \mathrm{MHA}(Q{=}T,\; K{=}I,\; V{=}I) \\
        H_{tv} &= \mathrm{MHA}(Q{=}I,\; K{=}T,\; V{=}T)
    """

    def __init__(self, txt_dim: int, img_dim: int, hidden_dim: int,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.t2i = nn.MultiheadAttention(hidden_dim, num_heads,
                                         dropout=dropout, batch_first=True)
        self.i2t = nn.MultiheadAttention(hidden_dim, num_heads,
                                         dropout=dropout, batch_first=True)
        self.txt_proj = (nn.Linear(txt_dim, hidden_dim)
                         if txt_dim != hidden_dim else nn.Identity())
        self.img_proj = (nn.Linear(img_dim, hidden_dim)
                         if img_dim != hidden_dim else nn.Identity())
        self.ln_t = nn.LayerNorm(hidden_dim)
        self.ln_v = nn.LayerNorm(hidden_dim)

    def forward(self, txt_emb, img_emb, txt_mask=None, img_mask=None):
        t_h = self.txt_proj(txt_emb)
        i_h = self.img_proj(img_emb)

        kp_i = (img_mask == 0) if img_mask is not None else None
        kp_t = (txt_mask == 0) if txt_mask is not None else None

        h_vt, _ = self.t2i(query=t_h, key=i_h, value=i_h,
                           key_padding_mask=kp_i)
        h_vt = self.ln_t(h_vt + t_h)

        h_tv, _ = self.i2t(query=i_h, key=t_h, value=t_h,
                           key_padding_mask=kp_t)
        h_tv = self.ln_v(h_tv + i_h)
        return h_vt, h_tv


# ── Module 3 ─────────────────────────────────────────────────────────────

class DynamicGatedFusion(nn.Module):
    r"""Similarity-guided adaptive fusion with gated classification head.

    .. math::
        s &= \cos(v_{cls},\, t_{cls}),\quad w = 1 - s \\
        v &= w \cdot \mathrm{proj}(\mathrm{pool}(H_{vt}) \| \mathrm{pool}(H_{tv}))
            + (1{-}w) \cdot \mathrm{proj}(t_{cls} \| v_{cls})
    """

    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.3):
        super().__init__()
        self.inter_proj  = nn.Linear(hidden_dim * 2, hidden_dim)
        self.global_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.classifier  = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, h_vt, h_tv, t_cls, v_cls, t_mask=None, i_mask=None):
        cos = torch.sum(
            F.normalize(t_cls, dim=1) * F.normalize(v_cls, dim=1),
            dim=1, keepdim=True,
        ).clamp(-1.0, 1.0)
        w = 1.0 - cos

        feat_inter  = self.inter_proj(torch.cat(
            [_masked_mean(h_vt, t_mask), _masked_mean(h_tv, i_mask)], dim=1))
        feat_global = self.global_proj(torch.cat([t_cls, v_cls], dim=1))

        return self.classifier(w * feat_inter + (1.0 - w) * feat_global)

# CoT-MFN

This repo provides the official implementation of **CoT-MFN** as described in the paper:
*CoT-MFN: Chain-of-Thought Enhanced Multimodal Fusion Network for Explainable Harmful Meme Detection*.

🎉 **This paper has been accepted by PRCV 2026.**

## Abstract

Multimodal harmful meme detection is a critical task in online content moderation, requiring models to jointly reason over visual and textual modalities to identify implicit harmful rhetoric. We propose **CoT-MFN**, a Chain-of-Thought Enhanced Multimodal Fusion Network that reframes harmful meme detection as an explicit reasoning problem. CoT-MFN repurposes MLLMs as offline structured semantic generators rather than end-to-end classifiers, eliminating both hallucination risks and online deployment cost concerns. Its Chain-of-Thought Knowledge Enhancement Module externalizes latent harmful logic through four progressive steps: visual perception, context association, mechanism reasoning, and summary induction. Complementing this, a Dynamic Gated Cross-Modal Alignment strategy employs bidirectional cross-attention for fine-grained reasoning-to-evidence alignment, while learned confidence gates adaptively suppress noisy or mismatched cross-modal signals. Extensive experiments across widely used benchmarks demonstrate that CoT-MFN consistently outperforms state-of-the-art methods, while the reasoning chains yield human-readable rationales that enhance model interpretability.

## Framework

![CoT-MFN Framework](figures/CoT_MFN_framework.png)

## Source Code Structure

```text
└── code/
    ├── cotmfn/           # core library
    │   ├── config.py     # hyperparameters & dataset paths
    │   ├── model.py      # CoTMFN model
    │   ├── modules.py    # sub-modules (Intra-modal Alignment, Co-Attention, Dynamic Gated Fusion)
    │   ├── dataset.py    # MemeDataset & Collator
    │   ├── cot.py        # Stage 2 — CoT generation
    │   └── utils.py      # shared utilities
    ├── gen_cot.py        # entry: Stage 2
    ├── train.py          # entry: Stage 3
    └── requirements.txt
```

## Dataset

Due to copyright restrictions, the raw datasets are not included in this repository. Please refer to the original dataset papers to obtain the data.

- **FHM** — Facebook Hateful Memes
- **MAMI** — SemEval-2022 Task 5
- **HarMeme** — Harmful Memes in COVID-19 & US Politics
- **PrideMM** — LGBTQ+ Harmful Memes

After downloading, organize each dataset as follows:

```text
data_FHM/
├── train_data_FHM.json
├── val_data_FHM.json
├── test_data_FHM.json
└── FHM/          # image folder
```

## Usage

### Requirement

```bash
conda create -n cot-mfn python=3.10
conda activate cot-mfn
pip install -r code/requirements.txt
```

### Run

#### Step 1: Offline CoT Generation
Generate structured reasoning paths using Qwen2.5-VL:
```bash
python code/gen_cot.py --dataset FHM --local-model Qwen/Qwen2.5-VL-14B-Instruct
```
This script runs with automatic resume support, writing the four generated CoT fields directly back into the dataset JSON files in-place.

#### Step 2: Classifier Training
Train the CoT-MFN classifier on the cached CoT reasoning and images:
```bash
python code/train.py
```
This stage uses frozen encoders and a compact fusion layer, enabling real-time inference latency comparable to standard CLIP baselines while avoiding the computational overhead of online MLLM generation.

All hyperparameters are in `code/cotmfn/config.py`.

## Citation

If you find this work useful for your research, please cite:

```bibtex
@inproceedings{cotmfn2026,
  title={CoT-MFN: Chain-of-Thought Enhanced Multimodal Fusion Network for Explainable Harmful Meme Detection},
  author={Your Authors List},
  booktitle={Proceedings of the 9th Chinese Conference on Pattern Recognition and Computer Vision (PRCV)},
  year={2026}
}
```

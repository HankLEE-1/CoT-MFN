#!/usr/bin/env python3
"""Stage 2 — Generate Chain-of-Thought (CoT) reasoning.

For each meme in the dataset JSON files, this script calls a locally deployed
Qwen2.5-VL model to produce structured reasoning across four dimensions:
Visual Elements, Context, Mechanism, and Summary.
Results are written back into the dataset JSON files in-place.

The script supports resume: items that already have all four CoT fields are
skipped automatically, so interrupted runs can be safely restarted.

Example
-------
    # Run with defaults (reads COTMFN_DATASET env var, falls back to FHM):
    python gen_cot.py

    # Specify paths explicitly:
    python gen_cot.py --data-dir ../data_MAMI --image-dir ../data_MAMI/MAMI

    # Point to a custom local model:
    python gen_cot.py --local-model /data/models/Qwen2.5-VL-14B-Instruct
"""

import argparse
import os
import time

from cotmfn.config import COT_CONFIG, DATASET_PATHS
from cotmfn.cot import generate
from cotmfn.utils import format_time, setup_logger

logger = setup_logger(__name__, log_file=None)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CoT-MFN Stage 2 — CoT reasoning generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset / path arguments
    p.add_argument(
        "--dataset", default=os.environ.get("COTMFN_DATASET", "FHM"),
        choices=list(DATASET_PATHS.keys()),
        help="Preset dataset name used to resolve default paths from cotmfn/config.py.",
    )
    p.add_argument("--data-dir", default=None,
                   help="Directory containing the dataset JSON files (overrides preset).")
    p.add_argument("--image-dir", default=None,
                   help="Directory containing the meme images (overrides preset).")

    # LMM backend
    p.add_argument("--local-model", default=COT_CONFIG["local_model"],
                   help="HuggingFace model ID or local path for Qwen2.5-VL. "
                        "Requires ~28 GB VRAM for the 14B variant.")

    args = p.parse_args()

    # Resolve unset paths from dataset preset
    preset = DATASET_PATHS.get(args.dataset, {})
    if args.data_dir is None:
        args.data_dir = os.environ.get(
            "COTMFN_DATA_DIR",
            os.path.dirname(preset.get("train_data", "")),
        )
    if args.image_dir is None:
        args.image_dir = os.environ.get(
            "COTMFN_IMAGE_DIR",
            preset.get("image_dir", ""),
        )

    return args


def main() -> None:
    args = parse_args()

    # Propagate CLI overrides into the runtime config used by cotmfn.cot
    import cotmfn.cot as _cot_mod
    _cot_mod.COT_CONFIG = dict(_cot_mod.COT_CONFIG)
    _cot_mod.COT_CONFIG["local_model"] = args.local_model

    logger.info("=" * 60)
    logger.info("CoT-MFN  ·  Stage 2: CoT Reasoning Generation")
    logger.info("=" * 60)
    logger.info("Dataset        : %s", args.dataset)
    logger.info("Data dir       : %s", args.data_dir)
    logger.info("Image dir      : %s", args.image_dir)
    logger.info("LMM backend    : %s", args.local_model)
    logger.info("Resume mode    : enabled (completed items are skipped)")
    logger.info("-" * 60)

    t0 = time.time()
    generate(data_dir=args.data_dir, image_dir=args.image_dir)
    elapsed = format_time(time.time() - t0)

    logger.info("-" * 60)
    logger.info("CoT generation complete.  Total time: %s", elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

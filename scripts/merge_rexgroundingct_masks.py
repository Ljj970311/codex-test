#!/usr/bin/env python3
"""Merge all entity masks in each CT volume into a unified foreground mask.

This script is designed for preparing ReXGroundingCT-style data where one CT
volume may have multiple entity-level masks. For each case directory, it
combines all mask volumes via voxel-wise logical OR and writes a single binary
foreground mask (0/1), which can be used for 3D binary segmentation.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np


MASK_EXTENSIONS = (".nii", ".nii.gz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge all entity masks per CT case by voxel-wise OR to generate "
            "a unified binary foreground mask."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Input root directory. Each immediate subdirectory is treated as one case.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory where merged masks and metadata will be written.",
    )
    parser.add_argument(
        "--mask-glob",
        type=str,
        default="*mask*.nii*",
        help=(
            "Glob expression used recursively inside each case directory to find "
            "entity masks (default: '*mask*.nii*')."
        ),
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="foreground_mask.nii.gz",
        help="Filename of the merged mask in each output case folder.",
    )
    parser.add_argument(
        "--strict-shape",
        action="store_true",
        help="Fail the whole run when mask shape/affine mismatch is detected.",
    )
    return parser.parse_args()


def is_nifti(path: Path) -> bool:
    suffix = "".join(path.suffixes)
    return any(suffix.endswith(ext) for ext in MASK_EXTENSIONS)


def iter_case_dirs(root: Path) -> Iterable[Path]:
    for path in sorted(root.iterdir()):
        if path.is_dir():
            yield path


def merge_case_masks(case_dir: Path, mask_glob: str) -> tuple[np.ndarray, nib.Nifti1Image, int]:
    mask_paths = [p for p in sorted(case_dir.rglob(mask_glob)) if p.is_file() and is_nifti(p)]
    if not mask_paths:
        raise FileNotFoundError(f"No mask files found in '{case_dir}' using glob '{mask_glob}'.")

    merged: np.ndarray | None = None
    reference_img: nib.Nifti1Image | None = None

    for idx, mask_path in enumerate(mask_paths):
        img = nib.load(str(mask_path))
        data = img.get_fdata() > 0

        if idx == 0:
            merged = data.astype(np.bool_)
            reference_img = img
            continue

        assert merged is not None and reference_img is not None

        if data.shape != merged.shape:
            raise ValueError(
                f"Shape mismatch in case '{case_dir.name}': {mask_path} has {data.shape}, "
                f"expected {merged.shape}."
            )

        if not np.allclose(img.affine, reference_img.affine):
            raise ValueError(
                f"Affine mismatch in case '{case_dir.name}': {mask_path} affine differs "
                "from first mask."
            )

        merged |= data

    assert merged is not None and reference_img is not None
    return merged.astype(np.uint8), reference_img, len(mask_paths)


def main() -> None:
    args = parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    case_dirs = list(iter_case_dirs(args.input_dir))
    if not case_dirs:
        raise FileNotFoundError(
            f"No case directories found under input root: {args.input_dir}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "merge_summary.csv"

    rows = []
    for case_dir in case_dirs:
        try:
            merged, reference_img, num_masks = merge_case_masks(case_dir, args.mask_glob)
        except Exception as exc:  # noqa: BLE001
            if args.strict_shape:
                raise
            print(f"[WARN] Skip case '{case_dir.name}': {exc}")
            continue

        output_case_dir = args.output_dir / case_dir.name
        output_case_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_case_dir / args.output_name

        merged_img = nib.Nifti1Image(merged, affine=reference_img.affine, header=reference_img.header)
        nib.save(merged_img, str(output_path))

        rows.append(
            {
                "case_id": case_dir.name,
                "num_entity_masks": num_masks,
                "foreground_voxels": int(merged.sum()),
                "total_voxels": int(merged.size),
                "foreground_ratio": float(merged.mean()),
                "output_path": str(output_path.relative_to(args.output_dir)),
            }
        )

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "num_entity_masks",
                "foreground_voxels",
                "total_voxels",
                "foreground_ratio",
                "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Finished. Wrote {len(rows)} merged masks to: {args.output_dir}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()

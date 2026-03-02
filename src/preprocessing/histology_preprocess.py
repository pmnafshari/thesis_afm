"""
Histology whole slide image (WSI) preprocessing pipeline.

This script opens SVS files, selects the correct magnification level,
detects tissue regions, extracts non-overlapping patches,
and saves them as PNG files.

Input:  SVS files in data/raw/histology/
Output: PNG patch images in data/processed/patches/<sample_id>/
"""

import os
import numpy as np
from pathlib import Path
from datetime import date
import yaml
from tqdm import tqdm

try:
    import openslide
except ImportError:
    raise ImportError(
        "openslide-python is required. Install it with: pip install openslide-python\n"
        "You may also need to install the OpenSlide C library: https://openslide.org/"
    )

from PIL import Image


def load_config(config_path: str) -> dict:
    """Load dataset configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def find_best_level(slide: openslide.OpenSlide, target_magnification: float) -> int:
    """
    Find the pyramid level in the SVS file that is closest to the target magnification.

    SVS files store the base magnification in the metadata.
    Each level downsamples the image by a factor of 2.
    """
    base_mag = float(slide.properties.get(
        openslide.PROPERTY_NAME_OBJECTIVE_POWER, 40
    ))
    downsample_needed = base_mag / target_magnification

    # Find the level whose downsample factor is closest to what we need
    downsamples = slide.level_downsamples
    diffs = [abs(d - downsample_needed) for d in downsamples]
    best_level = int(np.argmin(diffs))
    return best_level


def is_tissue_patch(patch_rgb: np.ndarray, threshold: float) -> bool:
    """
    Check if a patch contains enough tissue to be useful.

    Uses the saturation channel of the HSV color space.
    Background (glass/white space) has low saturation.
    Tissue has higher saturation.
    """
    from PIL import Image as PILImage
    import colorsys

    # Convert to float in [0, 1]
    patch_f = patch_rgb.astype(np.float32) / 255.0

    # Compute saturation for each pixel
    saturation = np.zeros(patch_f.shape[:2], dtype=np.float32)
    for i in range(patch_f.shape[0]):
        for j in range(patch_f.shape[1]):
            r, g, b = patch_f[i, j]
            _, s, _ = colorsys.rgb_to_hsv(r, g, b)
            saturation[i, j] = s

    tissue_fraction = np.mean(saturation > 0.05)
    return tissue_fraction >= threshold


def is_tissue_patch_fast(patch_rgb: np.ndarray, threshold: float) -> bool:
    """
    Faster tissue detection using grayscale standard deviation.

    White background has very low standard deviation.
    Tissue has more color variation.
    """
    gray = np.mean(patch_rgb, axis=2)
    std_dev = np.std(gray)
    mean_val = np.mean(gray)

    # Reject very white or very uniform patches
    if mean_val > 230:
        return False
    if std_dev < 5.0:
        return False

    return True


def extract_patches_from_slide(
    slide: openslide.OpenSlide,
    level: int,
    patch_size: int,
    tissue_threshold: float,
    max_patches: int
) -> list:
    """
    Extract tissue patches from a whole slide image at a given pyramid level.

    Returns a list of PIL Image objects.
    """
    level_dims = slide.level_dimensions[level]
    w, h = level_dims

    patches = []
    step = patch_size   # no overlap

    coords = []
    for y in range(0, h - patch_size, step):
        for x in range(0, w - patch_size, step):
            coords.append((x, y))

    # Shuffle to get a diverse sample if we hit max_patches limit
    np.random.shuffle(coords)

    downsample = slide.level_downsamples[level]

    for (x, y) in coords:
        if len(patches) >= max_patches:
            break

        # Read region from the slide at the correct level
        # openslide.read_region takes coordinates in level-0 space
        x0 = int(x * downsample)
        y0 = int(y * downsample)

        patch = slide.read_region((x0, y0), level, (patch_size, patch_size))
        patch_rgb = np.array(patch.convert("RGB"))

        if is_tissue_patch_fast(patch_rgb, tissue_threshold):
            patches.append(patch.convert("RGB"))

    return patches


def preprocess_sample(
    sample_id: str,
    svs_path: Path,
    output_dir: Path,
    patch_cfg: dict
) -> int:
    """
    Extract and save patches from one SVS file.

    Returns the number of patches saved.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    patch_size = patch_cfg["patch_size"]
    target_mag = patch_cfg["magnification"]
    tissue_threshold = patch_cfg["tissue_threshold"]
    max_patches = patch_cfg["max_patches_per_slide"]

    slide = openslide.OpenSlide(str(svs_path))
    level = find_best_level(slide, target_mag)

    print(f"  {sample_id}: using level {level} "
          f"(dims: {slide.level_dimensions[level]})")

    patches = extract_patches_from_slide(
        slide, level, patch_size, tissue_threshold, max_patches
    )

    for i, patch in enumerate(patches):
        patch_name = f"{sample_id}_patch_{i:04d}.png"
        patch.save(output_dir / patch_name)

    slide.close()
    return len(patches)


def main():
    config_path = Path("config/dataset_config.yaml")
    config = load_config(str(config_path))

    raw_histology_dir = Path(config["paths"]["raw_histology"])
    processed_patches_dir = Path(config["paths"]["processed_patches"])
    svs_mapping = config["svs_files"]
    patch_cfg = config["patch_extraction"]

    today = date.today().isoformat()
    print(f"Histology preprocessing started on {today}")
    print(f"Source: {raw_histology_dir}")
    print(f"Output: {processed_patches_dir}")
    print(f"Patch size: {patch_cfg['patch_size']}px at {patch_cfg['magnification']}x magnification")
    print("-" * 50)

    if not raw_histology_dir.exists():
        raise FileNotFoundError(
            f"Raw histology directory not found: {raw_histology_dir}\n"
            "Please place your .svs files in data/raw/histology/ "
            "or update config/dataset_config.yaml."
        )

    total_patches = 0

    for sample_id, svs_filename in svs_mapping.items():
        svs_path = raw_histology_dir / svs_filename

        if not svs_path.exists():
            print(f"  Warning: {svs_path} not found, skipping.")
            continue

        output_dir = processed_patches_dir / sample_id

        n = preprocess_sample(
            sample_id=sample_id,
            svs_path=svs_path,
            output_dir=output_dir,
            patch_cfg=patch_cfg
        )

        total_patches += n
        print(f"  {sample_id}: {n} patches saved")

    print("-" * 50)
    print(f"Done. Total patches saved: {total_patches}")


if __name__ == "__main__":
    main()

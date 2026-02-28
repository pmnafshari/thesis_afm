"""
AFM force curve preprocessing pipeline.

Each HDF5 file is one map. Each map contains 225 force curves stored
as numbered groups (0, 1, 2, ..., 224). Each group has:
    force             -> force values [N]
    height (measured) -> measured height [m]
    segment           -> 0 = approach, 1 = retract
    height (piezo)    -> piezo height [m]
    time              -> time [s]

For each map file, all curves are preprocessed and saved as a single
2D NumPy array of shape (num_valid_curves, 512).

Output: one .npy file per map in data/processed/afm_curves/<sample_id>/
"""

import numpy as np
import h5py
import yaml
from pathlib import Path
from datetime import date
from tqdm import tqdm


APPROACH_SEGMENT = 0
TARGET_LENGTH = 512


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_all_curves_from_map(file_path: str) -> list:
    """
    Load all force curves from one HDF5 map file.

    Returns a list of dicts, one per curve:
        {force: np.ndarray, height: np.ndarray, segment: np.ndarray}
    """
    curves = []
    with h5py.File(file_path, "r") as f:
        # Groups are named "0", "1", ..., "224"
        for key in f.keys():
            group = f[key]
            # Skip if not a group with the expected subkeys
            if "force" not in group or "segment" not in group:
                continue
            curves.append({
                "force": group["force"][:].astype(np.float64),
                "height": group["height (measured)"][:].astype(np.float64),
                "segment": group["segment"][:].astype(np.int32)
            })
    return curves


def apply_spring_constant_correction(
    force_N: np.ndarray,
    spring_k_Nm: float
) -> np.ndarray:
    """
    Rescale force values when the recorded spring constant was incorrect.

    The AFM software records deflection * k to get force. If k was wrong,
    we correct: F_correct = F_recorded * (k_correct / k_recorded).
    Since the raw data already has force = deflection * k_recorded,
    multiply by the ratio to get the true force.
    """
    return force_N * spring_k_Nm


def extract_approach_trimmed(
    force_N: np.ndarray,
    height_m: np.ndarray,
    segment: np.ndarray,
    setpoint_nN: float
) -> tuple:
    """
    Keep only the approach segment and trim to the setpoint.

    Returns (force_approach, height_approach) trimmed to setpoint_nN.
    Returns (None, None) if the approach segment is empty after trimming.
    """
    setpoint_N = setpoint_nN * 1e-9

    approach_mask = segment == APPROACH_SEGMENT
    f = force_N[approach_mask]
    h = height_m[approach_mask]

    if len(f) == 0:
        return None, None

    # Trim: keep points where force does not exceed the setpoint
    valid = f <= setpoint_N
    f_trim = f[valid]
    h_trim = h[valid]

    if len(f_trim) < 10:
        return None, None

    return f_trim, h_trim


def normalize_to_fixed_length(force_N: np.ndarray) -> np.ndarray:
    """
    Normalize a single force curve to a fixed-length 1D array.

    Steps:
    1. Subtract minimum (baseline correction)
    2. Divide by maximum (scale to [0, 1])
    3. Resample to TARGET_LENGTH points using linear interpolation
    """
    f = force_N - force_N.min()
    f_max = f.max()
    if f_max > 0:
        f = f / f_max

    x_src = np.linspace(0, 1, len(f))
    x_dst = np.linspace(0, 1, TARGET_LENGTH)
    return np.interp(x_dst, x_src, f).astype(np.float32)


def process_map_file(
    file_path: Path,
    spring_k_Nm: float,
    setpoint_nN: float
) -> np.ndarray:
    """
    Process all curves in one map file.

    Returns a 2D array of shape (num_valid_curves, TARGET_LENGTH).
    Returns None if no valid curves were found.
    """
    curves_raw = load_all_curves_from_map(str(file_path))
    processed = []

    for curve in curves_raw:
        force = curve["force"]
        height = curve["height"]
        segment = curve["segment"]

        # Apply spring constant correction if needed
        if spring_k_Nm != 1.0:
            force = apply_spring_constant_correction(force, spring_k_Nm)

        # Extract approach segment and trim to setpoint
        f_trim, _ = extract_approach_trimmed(force, height, segment, setpoint_nN)

        if f_trim is None:
            continue

        # Normalize to fixed length
        curve_norm = normalize_to_fixed_length(f_trim)
        processed.append(curve_norm)

    if len(processed) == 0:
        return None

    return np.stack(processed, axis=0)   # shape: (num_curves, TARGET_LENGTH)


def preprocess_sample(
    sample_id: str,
    sample_dir: Path,
    output_dir: Path,
    spring_k_Nm: float,
    setpoint_nN: float
) -> tuple:
    """
    Process all map files in one sample directory.

    Saves one .npy file per map (shape: num_valid_curves x 512).
    Returns (num_maps_processed, total_curves_processed).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_files = sorted(sample_dir.glob("*.h5"))

    if len(h5_files) == 0:
        return 0, 0

    maps_done = 0
    total_curves = 0

    for h5_file in h5_files:
        result = process_map_file(h5_file, spring_k_Nm, setpoint_nN)

        if result is None:
            continue

        # Save as .npy — keep original filename stem for traceability
        out_name = h5_file.stem.replace(" ", "_") + ".npy"
        np.save(output_dir / out_name, result)

        maps_done += 1
        total_curves += result.shape[0]

    return maps_done, total_curves


def main():
    config_path = Path("config/dataset_config.yaml")
    config = load_config(str(config_path))

    raw_dir = Path(config["paths"]["raw_afm"])
    processed_dir = Path(config["paths"]["processed_afm"])
    spring_corrections = config.get("spring_constant_corrections", {})
    global_setpoint_nN = config["global_setpoint_trim_nN"]

    today = date.today().isoformat()
    print(f"AFM preprocessing started on {today}")
    print(f"Source:  {raw_dir}")
    print(f"Output:  {processed_dir}")
    print(f"Setpoint trim: {global_setpoint_nN} nN")
    print(f"Output per map: shape ({TARGET_LENGTH},) per curve, stacked as 2D array")
    print("-" * 60)

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw AFM directory not found: {raw_dir}\n"
            "Run scripts/migrate_raw_data.py first."
        )

    sample_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    total_maps = 0
    total_curves = 0

    for sample_dir in tqdm(sample_dirs, desc="Samples"):
        sample_id = sample_dir.name

        correction = spring_corrections.get(sample_id, {})
        spring_k = correction.get("spring_constant_Nm", 1.0)
        sample_setpoint = correction.get("setpoint_nN", None)
        setpoint = sample_setpoint if sample_setpoint is not None else global_setpoint_nN

        output_sample_dir = processed_dir / sample_id

        n_maps, n_curves = preprocess_sample(
            sample_id=sample_id,
            sample_dir=sample_dir,
            output_dir=output_sample_dir,
            spring_k_Nm=spring_k,
            setpoint_nN=setpoint
        )

        total_maps += n_maps
        total_curves += n_curves
        print(f"  {sample_id:8s}: {n_maps:3d} maps, {n_curves:5d} curves  "
              f"(k={spring_k} N/m, setpoint={setpoint:.1f} nN)")

    print("-" * 60)
    print(f"Done. {total_maps} map files -> {total_curves} valid curves")
    print(f"Saved to: {processed_dir}")


if __name__ == "__main__":
    main()

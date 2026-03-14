"""
Raw data migration script.

Reads all sample folders from materials/ and copies:
  - .h5 files  ->  data/raw/afm/<sample_id>/
  - .svs files ->  data/raw/histology/

The sample ID is derived from the folder name by:
  1. Removing trailing underscores and spaces
  2. Removing internal spaces  (e.g. "3374 A" -> "3374A")

Run from the project root:
    python scripts/migrate_raw_data.py

Use --dry-run to preview what will happen without copying anything.
Use --move instead of --copy to move files (original files will be deleted).
"""

import argparse
import shutil
from pathlib import Path


# -------------------------------------------------------
# Configuration
# -------------------------------------------------------
MATERIALS_DIR = Path("materials")
AFM_OUTPUT_DIR = Path("data/raw/afm")
HISTOLOGY_OUTPUT_DIR = Path("data/raw/histology")

# Folders inside materials/ that are not sample data folders
SKIP_FOLDERS = {"digital histology"}
SKIP_FILES = {"Info file.docx", "info_temp.txt"}


def derive_sample_id(folder_name: str) -> str:
    """
    Convert a materials folder name to a clean sample ID.

    Examples:
        "224 _"   -> "224"
        "1125_"   -> "1125"
        "3374 A"  -> "3374A"
        "3107 A"  -> "3107A"
        "753 B"   -> "753B"
        "1347"    -> "1347"
    """
    # Remove all spaces and trailing underscores
    sample_id = folder_name.replace(" ", "").rstrip("_")
    return sample_id


def collect_transfers(dry_run: bool = True) -> list:
    """
    Scan materials/ and build a list of (source, destination) pairs.

    Returns a list of dicts:
        {source: Path, destination: Path, type: "afm" or "histology"}
    """
    transfers = []

    for item in sorted(MATERIALS_DIR.iterdir()):
        # Skip non-directory items and known non-sample files
        if item.name in SKIP_FILES:
            continue

        if item.is_file():
            # SVS files directly in materials/ (not expected, but handle gracefully)
            if item.suffix.lower() == ".svs":
                dest = HISTOLOGY_OUTPUT_DIR / item.name
                transfers.append({"source": item, "destination": dest, "type": "histology"})
            continue

        if not item.is_dir():
            continue

        # Handle the digital histology folder separately
        if item.name in SKIP_FOLDERS:
            for svs_file in item.glob("*.svs"):
                dest = HISTOLOGY_OUTPUT_DIR / svs_file.name
                transfers.append({"source": svs_file, "destination": dest, "type": "histology"})
            continue

        # This is a sample folder
        sample_id = derive_sample_id(item.name)
        h5_files = sorted(item.glob("*.h5"))

        if len(h5_files) == 0:
            print(f"  Warning: no .h5 files found in '{item.name}', skipping.")
            continue

        sample_output_dir = AFM_OUTPUT_DIR / sample_id

        for h5_file in h5_files:
            dest = sample_output_dir / h5_file.name
            transfers.append({
                "source": h5_file,
                "destination": dest,
                "type": "afm",
                "sample_id": sample_id
            })

    return transfers


def print_summary(transfers: list):
    """Print a grouped summary of all planned transfers."""
    from collections import defaultdict
    groups = defaultdict(list)

    for t in transfers:
        key = t.get("sample_id", "histology")
        groups[key].append(t)

    print(f"\nTransfer summary ({len(transfers)} total files):")
    print("-" * 60)

    for key in sorted(groups.keys()):
        items = groups[key]
        dest_dir = items[0]["destination"].parent
        print(f"  [{key}]  {len(items)} files  ->  {dest_dir}")

    print("-" * 60)


def run_transfers(transfers: list, move: bool = False, dry_run: bool = False):
    """
    Execute all planned file transfers.

    If dry_run is True, only print what would happen.
    If move is True, move files instead of copying them.
    """
    action = "MOVE" if move else "COPY"
    mode_label = "[DRY RUN] " if dry_run else ""

    skipped = 0
    done = 0

    for t in transfers:
        source = t["source"]
        dest = t["destination"]

        if not source.exists():
            print(f"  {mode_label}WARNING: source not found: {source}")
            skipped += 1
            continue

        if dest.exists():
            print(f"  {mode_label}SKIP (already exists): {dest.name}")
            skipped += 1
            continue

        print(f"  {mode_label}{action}: {source.name}  ->  {dest.parent.name}/")

        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if move:
                shutil.move(str(source), str(dest))
            else:
                shutil.copy2(str(source), str(dest))

        done += 1

    print(f"\n{'[DRY RUN] ' if dry_run else ''}Done. {done} files transferred, {skipped} skipped.")


def main():
    parser = argparse.ArgumentParser(
        description="Migrate raw data from materials/ to data/raw/"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview transfers without copying any files"
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying them (original files will be deleted)"
    )
    args = parser.parse_args()

    if not MATERIALS_DIR.exists():
        print(f"Error: materials/ directory not found at {MATERIALS_DIR.resolve()}")
        print("Run this script from the project root directory.")
        return

    print(f"Source:            {MATERIALS_DIR.resolve()}")
    print(f"AFM output:        {AFM_OUTPUT_DIR.resolve()}")
    print(f"Histology output:  {HISTOLOGY_OUTPUT_DIR.resolve()}")
    print(f"Mode:              {'DRY RUN' if args.dry_run else ('MOVE' if args.move else 'COPY')}")

    transfers = collect_transfers()
    print_summary(transfers)

    if args.dry_run:
        print("\nThis is a dry run. No files have been copied.")
        print("Run without --dry-run to execute the transfers.")
        return

    # Ask for confirmation before moving (destructive)
    if args.move:
        answer = input("\nYou chose MOVE mode. Original files will be deleted. Continue? (yes/no): ")
        if answer.strip().lower() != "yes":
            print("Cancelled.")
            return

    run_transfers(transfers, move=args.move, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

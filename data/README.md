# Data

This folder holds all raw and processed data. It is not tracked by git because the files are too large.

## Subfolders

raw/afm contains the original HDF5 (.h5) files organized by sample ID. Each sample has its own subfolder named after the sample ID.

raw/histology contains the three whole slide image files (.svs format) for samples 1347, 2543, and 3464.

processed/afm_curves contains preprocessed AFM force curves saved as NumPy arrays (.npy files). Each file holds the normalized approach segment for one map.

processed/patches contains image patches extracted from the SVS files. Patches are saved as PNG files in subfolders named by sample ID.

processed/splits contains the train, validation, and test split index files. These are JSON files that list which samples or curves belong to each split.

## How to Populate

Run the preprocessing scripts in order:

1. src/preprocessing/afm_preprocess.py to generate processed/afm_curves/
2. src/preprocessing/histology_preprocess.py to generate processed/patches/
3. src/preprocessing/build_dataset.py to generate processed/splits/

Before running, place the raw .h5 files and .svs files in the correct raw/ subfolders, or update the paths in config/dataset_config.yaml to point to your actual data location.

## Changes and Updates

The processed AFM curves folder initially contained 18 samples (9 labeled, 9 unlabeled). After receiving new labels, 14 additional samples were preprocessed, bringing the total to 23 Meningothelial samples used for training. Non Meningothelial samples (1125, 1347, 2543) remain in the processed folder but are excluded from the dataset splits.

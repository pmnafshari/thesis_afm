# Preprocessing

This folder contains the scripts that convert raw data into a format that the models can use.

## Scripts

afm_preprocess.py reads the raw HDF5 files for all samples. It applies spring constant corrections where needed (samples 3374A, 3374B, 753A, 753B), trims each force curve to the global 300 nN setpoint, extracts the approach segment, normalizes the curve to a fixed length of 512 points, and saves the result as a NumPy .npy file.

histology_preprocess.py opens each SVS whole slide image file. It finds the pyramid level closest to 20x magnification, detects tissue regions to avoid blank background patches, and saves non-overlapping patches of 224 x 224 pixels as PNG files.

build_dataset.py combines the processed AFM curves and histology patches. It reads the label assignments from the config file and creates train, validation, and test split index files in JSON format. The split is done at the sample level so that all curves from one patient go into the same set.

## Order of Execution

Run the scripts in this order:

1. afm_preprocess.py
2. histology_preprocess.py
3. build_dataset.py

## Inputs and Outputs

afm_preprocess.py reads from data/raw/afm/ and writes to data/processed/afm_curves/.

histology_preprocess.py reads from data/raw/histology/ and writes to data/processed/patches/.

build_dataset.py reads from data/processed/ and writes JSON index files to data/processed/splits/.

## Notes

All settings such as patch size, setpoint value, and spring constant corrections are read from config/dataset_config.yaml. Do not hardcode values in the scripts.

The split files include a date in their filename so that different versions of the dataset can be compared.

## Changes and Updates

Spring constant corrections were applied for samples 3374A, 3374B (1.586 N/m) and 753A (1.835 N/m). The global setpoint trim is 300 nN. When the dataset was expanded from 9 to 23 samples, 14 new samples were preprocessed using the same pipeline. The preprocessing code was not changed.

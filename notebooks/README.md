# Notebooks

This folder contains Jupyter notebooks for running experiments on external platforms.

## Files

train_colab.ipynb is a notebook designed for Google Colab. It mounts Google Drive, extracts the project, installs dependencies, checks GPU availability, updates config for CUDA, runs LOSO cross validation, and copies results back to Drive.

## How to Use

1. Zip the thesis_afm folder and upload it to Google Drive root.
2. Open train_colab.ipynb in Google Colab.
3. Change runtime type to GPU (T4 or better).
4. Run all cells in order.
5. Results will be zipped and saved back to Google Drive.

## Changes and Updates

The notebook was created on 2026-03-19 to allow faster training on GPU hardware. It automatically changes the device from mps to cuda and sets num workers to 2 for Colab compatibility.

# Configuration

This folder contains the configuration files for the project. All settings that can change between experiments are stored here so that the source code does not need to be modified.

## Files

dataset_config.yaml defines the dataset structure. It contains the list of samples, their labels for both tasks, spring constant correction values for specific samples, the global setpoint trim value, and the mapping between sample IDs and SVS histology files.

train_config.yaml defines training hyperparameters. It contains settings for the optimizer, learning rate scheduler, loss function, batch size, model selection, and output paths.

## How to Use

Both configuration files are loaded at the start of each experiment script using PyYAML. If you want to change a hyperparameter or add a new sample, edit the YAML file instead of modifying the source code.

## Notes

Labels in dataset_config.yaml have been updated with confirmed clinical annotations from the supervisor. Task 1 labels cover meningioma subtype (0 = Meningothelial, 1 = Psammomatous). Task 2 labels cover WHO grade (0 = Grade 1, 1 = Grade 2).

## Changes and Updates

Labels were initially placeholders for 9 samples. After receiving supervisor feedback, all 23 Meningothelial samples now have confirmed labels.

Two label corrections were applied: sample 224 changed from G1 to G2, and sample 3107A changed from G2 to G1.

Non Meningothelial samples (1125, 1347, 2543, 231A, 231B) are excluded from active training but their entries remain commented out in the config for future use.

In train_config.yaml, batch size was changed from 32 to 128, max epochs from 100 to 20, early stopping patience from 15 to 5, and num workers from 4 to 0 (macOS compatibility).

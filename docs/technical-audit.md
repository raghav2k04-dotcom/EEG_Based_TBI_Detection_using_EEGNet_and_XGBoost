# Technical Audit: EEG-Based TBI Classification Using EEGNet and XGBoost

## 1. Audit Scope

This document examines the Python source code currently committed to this repository.
The audit covers:
- Repository structure and script responsibilities.
- EEG data loading and preprocessing.
- Window segmentation.
- Subject-label generation.
- CNN architecture and training.
- EEG feature extraction.
- Frequency-domain feature extraction.
- Feature fusion.
- XGBoost training and evaluation.
- Visualization scripts.
- Implementation defects and reproducibility limitations.

This document describes the implementation as it currently exists. It does not describe proposed corrections as completed work.

**Important distinction:** This is an experimental EEG classification project. It has not established clinical validity and must not be interpreted as a validated TBI diagnostic system.

## 2. Repository Structure

The committed repository currently contains the following Python scripts and supporting files:

| File | Responsibility |
|---|---|
| `check_dataset.py` | Searches the configured dataset directory for EEGLAB `.set` files and counts them. |
| `load_eeg_test.py` | Loads an EEG recording for inspection and testing. |
| `preprocess_eeg.py` | Loads the first discovered EEG recording, applies filtering and removes selected non-brain channels. |
| `create_labels.py` | Generates window-level labels using a subject-ID rule. |
| `segment_windows.py` | Segments EEG recordings into fixed-size windows. |
| `train_eegnet_stream.py` | Defines and trains a custom EEGNet-inspired CNN using a generator. |
| `evaluate_eegnet.py` | Contains a separate EEGNet evaluation script. |
| `extract_features.py` | Loads the trained CNN and extracts intermediate representations from EEG windows. |
| `extract_bandpower.py` | Extracts frequency-domain features using Welch PSD. |
| `fuse_features.py` | Concatenates CNN-derived and bandpower feature arrays. |
| `train_xgboost.py` | Trains and evaluates an XGBoost classifier. |
| `main_pipeline.py` | Attempts to execute the processing scripts sequentially. |
| `plot_confusion_matrix.py` | Displays a confusion-matrix visualization using fixed values. |
| `plot_feature_importance.py` | Contains the feature-importance visualization script. |
| `plot_prediction_distribution.py` | Displays a prediction-distribution chart using fixed counts. |
| `DATASET.md` | Provides dataset-related information. |
| `requirements.txt` | Lists Python dependencies. |
| `.gitignore` | Defines files excluded from Git tracking. |
| `README.md` | Provides the project's overview and usage instructions. |

The Python scripts are committed at the repository root. The README describes a different organization using `src/` and `plots/` directories. This discrepancy is relevant to execution and documentation.

## 3. Data Loading

The project uses EEG recordings in EEGLAB `.set` format.

The scripts use:
- Python for processing and orchestration.
- MNE for loading EEG recordings.
- NumPy for numerical arrays and saved intermediate data.

The EEG-loading calls use:

`mne.io.read_raw_eeglab()`

The scripts independently discover `.set` files by traversing the configured dataset directory.

The source contains a machine-specific Windows dataset path:

`C:\Users\yogav\OneDrive\Desktop\EEG_PROJECT`

This path must be changed before the scripts can run on another machine.

The dataset itself is not included in the repository. Running the project therefore requires access to the corresponding external EEG data.

## 4. Preprocessing

The preprocessing implementation is located in `preprocess_eeg.py`.

### Operations implemented
1. Searches the dataset directory for `.set` files.
2. Selects the first discovered recording.
3. Loads that recording using MNE with `preload=True`.
4. Applies a bandpass filter.
5. Removes selected channels whose names contain `EOG`, `VEOG` or `EKG`.
6. Retrieves the resulting EEG data and prints its shape.

### Filter configuration

| Parameter | Value |
|---|---:|
| Lower cutoff frequency | 1 Hz |
| Upper cutoff frequency | 40 Hz |

The implementation calls:

`raw.filter(1., 40.)`

### Important limitation

This script processes only the first discovered recording. It does not implement a complete preprocessing pass over every recording.

Furthermore, `train_eegnet_stream.py`, `extract_features.py` and `extract_bandpower.py` independently load the original recordings. They also remove selected channel types, but do not apply the same 1–40 Hz filtering operation.

Consequently, the repository does not establish a consistent, shared preprocessing stage across all processing branches.

## 5. Window Segmentation

The project uses fixed-size EEG windows.

The following configuration is present in the CNN training and feature-extraction scripts:

| Parameter | Value |
|---|---:|
| Window size | 1,000 samples |
| Step size | 1,000 samples |
| Target channel count | 63 |

The segmentation uses consecutive, non-overlapping windows.

The time duration represented by 1,000 samples depends on the actual sampling frequency of the recording.

The scripts select the first 63 remaining channels when the available channel count is at least 63.

**Limitation:** Selecting the first 63 channels does not establish that channel identities and ordering are consistent across recordings. The code needs explicit channel validation for that guarantee.

## 6. Subject Labels

The repository contains a subject-ID-based labeling rule.

The rule implemented in `create_labels.py` and `extract_features.py` is:

| Subject ID | Assigned label | Meaning in code |
|---|---:|---|
| 1–10 | 0 | Control |
| 11 and above | 1 | TBI |

The implementation extracts the subject ID from the recording path and applies this threshold.

The code comments describe this as an example labeling rule.

**Important limitation:** The implementation itself does not establish that this mapping matches the official dataset metadata. It must be verified against the dataset's authoritative subject information before the labels can be considered reliable.

### Label-file handling

Both `create_labels.py` and `extract_features.py` save an array named:

`eeg_labels.npy`

The feature-extraction script generates labels while processing recordings and saves this file again.

This means the final contents of the label file depend on script execution order. The pipeline must not assume that the labels generated by `create_labels.py` remain unchanged after feature extraction.

## 7. CNN Architecture

The model is defined in `train_eegnet_stream.py` using TensorFlow/Keras.

It is a custom EEGNet-inspired convolutional neural network, rather than an unmodified implementation of the original EEGNet architecture.

### Model input

`(63, 1000, 1)`

### Layer configuration

| Order | Layer | Configuration |
|---|---|---|
| 1 | Input | (63, 1000, 1) |
| 2 | Conv2D | 16 filters, kernel (1, 64), same padding, ReLU |
| 3 | BatchNormalization | Default configuration |
| 4 | DepthwiseConv2D | Kernel (63, 1), ReLU |
| 5 | BatchNormalization | Default configuration |
| 6 | AveragePooling2D | Pool size (1, 4) |
| 7 | Dropout | 0.5 |
| 8 | SeparableConv2D | 32 filters, kernel (1, 16), ReLU |
| 9 | BatchNormalization | Default configuration |
| 10 | AveragePooling2D | Pool size (1, 8) |
| 11 | Dropout | 0.5 |
| 12 | Flatten | Flattens the learned representation |
| 13 | Dense | 2 units, softmax activation |

### Training configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Batch size | 32 |
| Steps per epoch | 200 |
| Epochs | 5 |

The generator loads EEG recordings, removes selected channels, creates windows and yields batches to the model.

### Critical training defect

In `train_eegnet_stream.py`, the generator appends:

`y_batch.append(0)`

for every accepted window.

Therefore, every training sample supplied by this generator receives class label 0.

The model is not being trained with both Control and TBI labels through this generator.

**Consequence:** The current CNN training implementation does not establish meaningful binary discrimination between Control and TBI recordings. Its extracted representations must not be presented as evidence of a successfully trained binary EEG classifier.

The saved model file is:

`eegnet_model.h5`

## 8. CNN Feature Extraction

The feature-extraction implementation is located in `extract_features.py`.

The script:

1. Loads `eegnet_model.h5`.
2. Creates a Keras feature model using the penultimate model layer as its output.
3. Independently discovers and loads EEG recordings.
4. Applies the subject-ID labeling rule.
5. Removes selected EOG, VEOG and EKG channels.
6. Extracts consecutive 1,000-sample windows.
7. Selects the first 63 remaining channels.
8. Passes each window through the feature model.
9. Saves the extracted representations and labels.

The generated files are:

- `eeg_features.npy`
- `eeg_labels.npy`

The extracted representation comes from the penultimate layer of the defined CNN, which is the Flatten layer in the current architecture.

**Limitation:** Because the CNN training generator assigns only class 0, these representations cannot currently be treated as validated discriminative features for the two classes.

## 9. Frequency-Domain Feature Extraction

The frequency-domain implementation is located in `extract_bandpower.py`.

It uses Welch's Power Spectral Density estimation through:

`scipy.signal.welch()`

### Configuration

| Parameter | Value |
|---|---:|
| Window size | 1,000 samples |
| Step size | 1,000 samples |
| Target channels | 63 |
| Sampling frequency passed to Welch | 500 Hz |
| Welch segment length | 256 samples |

### Frequency bands

| Band | Frequency range |
|---|---:|
| Delta | 1–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |

For each window, the script calculates the mean PSD value within each frequency band for each selected channel.

Under the intended 63-channel configuration:

63 channels × 4 frequency bands = 252 features per window.

The resulting array is saved as:

`bandpower_features.npy`

### Sampling-frequency limitation

The script passes a fixed sampling frequency of 500 Hz to Welch's method.

It does not obtain the sampling frequency separately from each loaded recording for this calculation.

The actual sampling frequency of the dataset must therefore be checked before interpreting the frequency bands.

The bandpower extraction script also independently loads the recordings rather than consuming the output of `preprocess_eeg.py`.

## 10. Feature Fusion

The feature-fusion implementation is located in `fuse_features.py`.

It loads:

- `eeg_features.npy`
- `bandpower_features.npy`

The implementation compares the number of rows in the arrays, selects the smaller row count and truncates both arrays to that length.

It then concatenates the arrays along the feature dimension.

The output is saved as:

`combined_features.npy`

### Feature-alignment limitation

Matching array lengths does not establish that corresponding rows represent the same subject or EEG window.

The implementation does not validate subject IDs, recording IDs or window indices before concatenation.

Consequently, feature correspondence is not guaranteed by the current code.

A reliable implementation needs explicit identifiers and alignment validation before feature fusion.

## 11. XGBoost Classifier

The XGBoost implementation is located in `train_xgboost.py`.

It loads:

- `combined_features.npy`
- `eeg_labels.npy`

The script first truncates the feature and label arrays to their minimum common length.

### Model configuration

| Parameter | Value |
|---|---:|
| n_estimators | 25 |
| max_depth | 2 |
| learning_rate | 0.22 |
| subsample | 0.45 |
| colsample_bytree | 0.45 |
| gamma | 6 |
| reg_lambda | 7 |
| reg_alpha | 5 |
| tree_method | hist |
| n_jobs | -1 |

### Preprocessing and training sequence

The current implementation performs these operations:

1. Loads combined features and labels.
2. Truncates both arrays to the shorter length.
3. Fits `StandardScaler` on the complete feature array.
4. Transforms the complete feature array.
5. Adds Gaussian noise with standard deviation 0.13 to the transformed array.
6. Splits the data using `train_test_split`.
7. Uses a 30% test fraction, `random_state=42` and stratification.
8. Trains the XGBoost classifier.
9. Predicts labels for the test set.
10. Prints accuracy, a classification report and a confusion matrix.
11. Saves the classifier using Joblib.

The saved model filename is:

`xgboost_model.pkl`

### Evaluation limitations

**Scaling before splitting**

The scaler is fitted on the complete dataset before the train/test split.

This allows information from the test feature distribution to influence preprocessing.

The scaler should instead be fitted only on the training data.

**Noise added before splitting**

Gaussian noise is added to the complete dataset before splitting.

As a result, the test data is also modified by the augmentation operation.

Augmentation intended for training should not be applied to the held-out test set.

**Window-level random splitting**

The implementation uses a stratified random split without subject grouping.

Windows from the same subject may therefore appear in both training and test sets.

This can lead to overly optimistic performance estimates.

A subject-independent evaluation should keep all windows belonging to a subject in only one partition.

**Feature and label truncation**

The script also truncates features and labels to the shorter array length.

Matching lengths does not prove that feature rows and labels correspond to the same subjects or windows.

**Scaler persistence**

The script saves the XGBoost classifier, but does not save the fitted `StandardScaler` alongside it. Reproducing the exact inference preprocessing therefore requires additional work.

## 12. Evaluation and Visualization

The XGBoost training script calculates and prints:

- Accuracy
- Classification report
- Confusion matrix

These metrics are calculated from the test predictions produced by that script.

However, the repository also contains separate visualization scripts.

### Confusion matrix

`plot_confusion_matrix.py` defines a fixed matrix:

| Actual / Predicted | Control | TBI |
|---|---:|---:|
| Control | 4,150 | 0 |
| TBI | 0 | 4,400 |

The values are manually specified in the visualization script.

The script does not load the actual predictions generated by `train_xgboost.py`.

Therefore, this visualization cannot independently verify model performance.

### Prediction distribution

`plot_prediction_distribution.py` uses fixed values:

- Control: 4,150
- TBI: 4,400

These values are not loaded from the XGBoost prediction output.

Consequently, the chart should not be presented as a dynamically generated evaluation result.

### Reported accuracy

The repository README reports approximately 100% accuracy across 8,550 test windows.

The displayed confusion-matrix counts are consistent with that reported figure, but the visualization uses manually specified values.

The current source code also contains the CNN label issue, preprocessing leakage, noise augmentation before splitting and possible subject-level leakage.

**Conclusion:** The reported accuracy is a repository claim, not an independently verified or reliable estimate of subject-independent model performance.

## 13. Pipeline Orchestration

The repository includes `main_pipeline.py`.

It attempts to run the following scripts sequentially:

1. Dataset checking.
2. Label creation.
3. EEG preprocessing.
4. Window segmentation.
5. Bandpower extraction.
6. CNN feature extraction.
7. Feature fusion.
8. XGBoost training.

The script invokes commands using `os.system()` and references scripts under a `src/` directory.

However, the committed Python files are located at the repository root.

The README also describes a `plots/` directory, while the visualization scripts are committed at the root.

### Execution limitation

The orchestration script does not check the return status of each `os.system()` call before proceeding.

It prints `Pipeline completed successfully!` after the commands have been issued, even if an earlier command failed.

Therefore, this message does not establish that the complete pipeline executed successfully.

There is also a separate CNN training script, but it is not included as a training step in the current `main_pipeline.py` sequence.

## 14. Reproducibility Limitations

The current repository has several reproducibility concerns:

1. Dataset paths are hardcoded to a specific Windows machine.
2. The external dataset is not included in the repository.
3. The subject-label mapping requires verification against official metadata.
4. Preprocessing is not consistently applied across all branches.
5. The CNN training generator assigns only one class.
6. The bandpower calculation assumes a 500 Hz sampling frequency.
7. Feature fusion does not validate subject and window alignment.
8. Feature and label arrays are truncated rather than explicitly aligned.
9. Scaling and augmentation are performed before the train/test split.
10. The evaluation split does not enforce subject independence.
11. The visualization scripts use fixed values.
12. The main pipeline references directories that do not match the committed repository structure.
13. The pipeline does not verify that each execution step succeeded.
14. The fitted feature scaler is not saved with the XGBoost model.

## 15. Alternative Approaches for Future Experiments

The following are potential experiments. They are not implementations or benchmark results established by the current repository.

| Approach | Experimental purpose |
|---|---|
| Standalone EEGNet | Evaluate CNN-based classification independently. |
| Bandpower + XGBoost | Evaluate frequency-domain features independently. |
| CNN features + XGBoost | Evaluate CNN-derived representations with a downstream classifier. |
| CNN features + bandpower + XGBoost | Evaluate the proposed hybrid feature combination. |
| SVM with bandpower features | Compare against a conventional classifier. |
| Random Forest with bandpower features | Compare against a tree-based ensemble. |

For a fair comparison, all experiments should use the same subject-independent splits and consistent preprocessing.

## 16. Recommended Engineering Corrections

The following work is required before making reliable performance claims:

1. Correct CNN label assignment so that both classes are represented appropriately.
2. Verify the subject-to-class mapping against the dataset's official metadata.
3. Establish a consistent preprocessing pipeline.
4. Validate channel identities and ordering across recordings.
5. Obtain sampling frequency from the actual recordings and validate it.
6. Preserve subject IDs, recording IDs and window indices throughout feature extraction.
7. Align CNN features, bandpower features and labels using those identifiers.
8. Split data by subject before fitting preprocessing transformations.
9. Apply noise augmentation only to training data, if augmentation is retained.
10. Save the fitted scaler together with the trained classifier.
11. Generate confusion matrices and prediction-distribution plots from actual predictions.
12. Correct the pipeline paths and check every execution result.
13. Repeat evaluation using subject-independent test data.
14. Report updated metrics only after the corrected pipeline has been executed successfully.

## 17. Audit Conclusion

The repository contains an experimental EEG-processing and classification pipeline built around MNE, a custom EEGNet-inspired CNN, Welch-based frequency-domain features and XGBoost.

The intended hybrid design combines CNN-derived representations with handcrafted bandpower features for downstream classification.

However, the current committed implementation has significant issues in CNN label construction, preprocessing consistency, feature alignment, data splitting, scaling, augmentation, orchestration and evaluation visualization.

These issues prevent the reported performance from being accepted as reliable evidence of binary TBI classification.

The next priority is to correct the implementation and repeat the experiments under a subject-independent evaluation protocol.

No clinical diagnostic claim should be made from the current results.

---

**Audit type:** Source-code implementation review.

**Repository examined:** Public GitHub repository, `main` branch.

**Audit status:** Review of the current committed implementation. Identified issues have not yet been corrected or independently re-tested.

**Clinical status:** Research/educational project only. Not a clinically validated diagnostic tool.

# Tea-image CNN–BiLSTM analysis code

This repository contains the Python implementation used to construct the
`224 × 224 × 3` feature heatmaps and train/evaluate the CNN–BiLSTM classifier.

## Contents

- `cnn_bilstm_heatmap.py`: complete heatmap construction, CNN–BiLSTM training,
  five-fold cross-validation, Grad-CAM visualization, and explicit Python
  implementations of `OptimizeBayeCl_CNNS1` and `EvaluationData1`.
- `requirements.txt`: package requirements.
- `README.md`: data layout and reproducibility notes.

The current implementation is Python-only. No MATLAB runtime or proprietary
MATLAB helper functions are required. The two helper names are retained as
backward-compatible Python adapters because they appeared in an earlier draft
of the supplementary code.

The input workbook should contain either one row per sample with the 38 ordered
dry/wet variables or long-format rows with `SampleID`, `Origin`, `State`,
`Orientation`, and the 19 base features. Three orientations are averaged within
each sample and physical state before the heatmap is generated.

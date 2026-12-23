# Model Card — CIFAR-10 CNN Classifier (Compact Variant)

A transparent record of what this model is, how it was trained and evaluated,
where it works well, and where it does not. Every number below comes from the
executed notebook in this repository; nothing is estimated or copied from
other projects.

## Model details

| Item | Value |
| --- | --- |
| Task | Image classification, 10 classes (CIFAR-10) |
| Input | 32 x 32 RGB images |
| Framework | TensorFlow / Keras |
| Architecture | Three convolutional blocks (32 / 64 / 128 filters), batch normalisation, dropout, 512-unit dense head |
| Source notebook | `notebooks/CIFAR10_CNN_Compact_Executed.ipynb` |

## Intended use

- Learning and demonstrating an end-to-end CNN workflow: stratified
  splitting, augmentation, training curves, test-set evaluation, per-class
  reporting and a confusion matrix.
- A readable baseline for comparing later architectures on the same split.

Out of scope: production image recognition, safety-critical decisions, or
any claim of state-of-the-art CIFAR-10 accuracy. The model is trained only
on 32 x 32 CIFAR-10 images and is not validated on other image sizes,
domains, or distributions.

## Training data and split

| Split | Images | Notes |
| --- | ---: | --- |
| Train | 45,000 | Stratified |
| Validation | 5,000 | Stratified |
| Test | 10,000 | Held out; used for final reporting only |

CIFAR-10 is downloaded automatically by `tensorflow.keras.datasets`.

## Training configuration

| Setting | Value |
| --- | --- |
| Optimiser | SGD |
| Learning rate | 0.01 |
| Momentum | 0.9 (Nesterov) |
| Epochs | Up to 45 |
| Regularisation | Batch normalisation, dropout, data augmentation |

## Evaluation results (test set, 10,000 images)

| Metric | Value |
| --- | ---: |
| Test loss | 0.7494 |
| Test accuracy | **73.89%** |

Per-class F1 highlights from the executed notebook:

| Class | F1 | Reading |
| --- | ---: | --- |
| automobile | 0.87 | Strongest class |
| ship | 0.85 | Strong |
| horse | 0.80 | Strong |
| deer | 0.66 | Harder |
| bird | 0.65 | Harder |
| cat | 0.53 | Hardest class |

The full per-class classification report and confusion matrix are in the
executed notebook. The pattern is the expected one for CIFAR-10: rigid,
distinctly shaped vehicles separate well, while visually similar animals
(cat / dog / deer / bird) confuse each other most.

## Limitations

- Accuracy is a compact-baseline result (73.89%), not a leaderboard result.
  Deeper residual architectures and longer schedules score far higher on
  CIFAR-10; this repository documents a clean, reproducible baseline instead.
- Single training run: no seed-averaged mean/variance is reported yet, so
  treat the third decimal as run-specific.
- No calibration, robustness, or out-of-distribution evaluation has been run.
- Performance on images outside the CIFAR-10 distribution is unmeasured.

## Reproduce

```bash
pip install -r requirements.txt
jupyter notebook notebooks/CIFAR10_CNN_Compact_Executed.ipynb
```

Validate notebook structure without TensorFlow:

```bash
python3 tools/validate_notebook.py notebooks/CIFAR10_CNN_Compact_Executed.ipynb
python3 -m unittest discover -s tests -v
```

See also `docs/REPRODUCIBILITY_CHECKLIST.md` and `docs/ROADMAP.md`.

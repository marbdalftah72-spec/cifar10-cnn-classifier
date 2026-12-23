# Reproducibility and results guide

This additive guide complements the README. It changes no notebook and no
reported number.

## What to run first

1. Install the pinned environment with `pip install -r requirements.txt`.
2. Open `notebooks/CIFAR10_CNN_Compact_Executed.ipynb` for the compact
   three-block model (32/64/128 filters, batch normalisation, dropout,
   512-unit dense head), or `CIFAR10_CNN_Project_EXECUTED.ipynb` for the
   main executed notebook.
3. Validate notebook structure without TensorFlow:
   `python3 tools/validate_notebook.py notebooks/CIFAR10_CNN_Compact_Executed.ipynb`
   then `python3 -m unittest discover -s tests -v`.

## Reading the reported result

- Split: 45,000 train / 5,000 validation (stratified) / 10,000 test.
- Optimiser: SGD, learning rate 0.01, momentum 0.9, Nesterov, up to 45 epochs.
- Final test loss 0.7494 and final test accuracy 73.89% are the compact
  variant figures recorded in the README.
- Strongest classes by F1: automobile 0.87, ship 0.85, horse 0.80.
  Hardest: cat 0.53, bird 0.65, deer 0.66. Treat the cat/dog-style
  confusions in the confusion matrix as the first place to look when
  improving augmentation or capacity.

## Logo

![CIFAR-10 CNN Classifier logo](assets/logo.svg)

Author: Ammar Abdel Fattah - AI Engineer.

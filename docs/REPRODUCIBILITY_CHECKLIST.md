# Reproducibility Checklist — CIFAR-10 CNN

Added as a companion to `CIFAR10_CNN_Project.ipynb` (Drive source notebook, 3-block VGG-style CNN, TensorFlow/Keras).

## Data protocol
- CIFAR-10: 50,000 training images and 10,000 test images, 32x32 RGB, 10 classes.
- Stratified 90/10 split of the training pool: 45,000 train / 5,000 validation.
- The test set stays untouched until final evaluation; never tune on it.

## Determinism
- Seed fixed at 42 (`PYTHONHASHSEED`, `random`, NumPy, TensorFlow, Keras).
- GPU memory growth is enabled when a GPU is present; CPU execution also works, only slower.

## Run
```bash
pip install -r requirements.txt
jupyter notebook CIFAR10_CNN_Project.ipynb
```
Run cells top to bottom. Generated figures and metrics land in `outputs/`.

## Verify the notebook itself
```bash
python -m pytest tests/ -q
```
The structure tests need only the Python standard library: they check the notebook is valid
nbformat, contains code cells, and carries no embedded credentials.

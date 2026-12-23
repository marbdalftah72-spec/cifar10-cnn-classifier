# CIFAR-10 CNN Classifier

Convolutional neural network for CIFAR-10 image classification, built with
TensorFlow/Keras. The repository contains fully executed notebooks: data
loading and stratified splitting, augmentation, training curves, test-set
evaluation, a per-class classification report and a confusion matrix.

## Notebooks

| Notebook | Description |
| --- | --- |
| `CIFAR10_CNN_Project_EXECUTED.ipynb` | Main executed notebook |
| `CIFAR10_CNN_Project.ipynb` | Clean (unexecuted) notebook |
| `notebooks/CIFAR10_CNN_Compact_Executed.ipynb` | Compact executed variant: three convolutional blocks (32/64/128 filters), batch normalisation, dropout and a 512-unit dense head |

## Compact variant results

- Split: 45,000 train / 5,000 validation (stratified) / 10,000 test
- Optimiser: SGD (learning rate 0.01, momentum 0.9, Nesterov), up to 45 epochs
- Final test loss: 0.7494
- Final test accuracy: **73.89%**
- Strongest classes: automobile (F1 0.87), ship (0.85), horse (0.80)
- Hardest classes: cat (F1 0.53), bird (0.65), deer (0.66)

## Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/CIFAR10_CNN_Compact_Executed.ipynb
```

CIFAR-10 is downloaded automatically by `tensorflow.keras.datasets`.

## Validate notebooks (no TensorFlow needed)

```bash
python3 tools/validate_notebook.py notebooks/CIFAR10_CNN_Compact_Executed.ipynb
python3 -m unittest discover -s tests -v
```

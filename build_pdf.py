#!/usr/bin/env python3
"""Build the CIFAR-10 CNN submission PDF strictly from evaluation_summary.json + real PNGs."""
import json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak, KeepTogether)

BASE = os.path.dirname(os.path.abspath(__file__))
OUTS = os.path.join(BASE, "outputs")
S = json.load(open(os.path.join(OUTS, "evaluation_summary.json")))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CM = S["confusion_matrix"]
total_errors = 10000 - sum(CM[i][i] for i in range(10))
catdog = CM[3][5] + CM[5][3]

ss = getSampleStyleSheet()
def st(name, **kw):
    base = kw.pop("parent", ss["Normal"])
    return ParagraphStyle(name, parent=base, **kw)
TITLE = st("t", fontName="Helvetica-Bold", fontSize=20, leading=25, alignment=TA_CENTER, textColor=colors.HexColor("#1a3a5c"))
SUB = st("s", fontName="Helvetica", fontSize=12.5, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
H1 = st("h1", fontName="Helvetica-Bold", fontSize=14.5, leading=19, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1a3a5c"))
H2 = st("h2", fontName="Helvetica-Bold", fontSize=12, leading=16, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1a3a5c"))
BODY = st("b", fontName="Helvetica", fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=5)
CELL = st("c", fontName="Helvetica", fontSize=9.5, leading=12.5)
CELLB = st("cb", fontName="Helvetica-Bold", fontSize=9.5, leading=12.5, textColor=colors.white)
CAP = st("cap", fontName="Helvetica-Oblique", fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#555555"), spaceBefore=2, spaceAfter=8)

def tbl(data, widths, header=True, align="CENTER"):
    t = Table(data, colWidths=widths, hAlign="CENTER")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db3c8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), align),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
                  ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]
    t.setStyle(TableStyle(style))
    return t

def hdr(texts):
    return [Paragraph(x, CELLB) for x in texts]
def row(vals):
    return [Paragraph(str(x), CELL) for x in vals]

doc = SimpleDocTemplate(os.path.join(BASE, "CIFAR10_CNN_Project_Ammar_Abdel_Fattah_Gouda_Saleh.pdf"),
                        pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                        topMargin=16 * mm, bottomMargin=16 * mm,
                        title="CNN Image Classification Using CIFAR-10",
                        author="Ammar Abdel Fattah Gouda Saleh")
W = A4[0] - 36 * mm
story = []

# ---------- Title ----------
story.append(Spacer(1, 6 * mm))
story.append(Paragraph("Neural Networks — Practical Assignment", TITLE))
story.append(Spacer(1, 2 * mm))
story.append(Paragraph("CNN Image Classification Using CIFAR-10", ParagraphStyle("t2", parent=TITLE, fontSize=16)))
story.append(Spacer(1, 3 * mm))
story.append(Paragraph("TensorFlow / Keras &nbsp;•&nbsp; Three-Block VGG-Style Convolutional Neural Network", SUB))
story.append(Spacer(1, 3 * mm))
story.append(Paragraph("Submitted by: <b>Ammar Abdel Fattah Gouda Saleh</b>",
                       ParagraphStyle("by", parent=SUB, fontSize=12, textColor=colors.HexColor("#1a3a5c"))))
story.append(Spacer(1, 5 * mm))
info = tbl([hdr(["Platform", "Hardware", "Framework", "Date"]),
            row(["Kaggle Notebook", "GPU T4 ×2", "TensorFlow 2.21.0", "November 28, 2026"])],
           [W * 0.27, W * 0.23, W * 0.27, W * 0.23])
story.append(info)
story.append(Spacer(1, 4 * mm))
hl = tbl([hdr(["Test Accuracy (Top-1)", "Test Accuracy (Top-3)", "Test Loss", "Macro F1-Score"]),
          row([f"{S['test_accuracy_top1']*100:.2f}%", f"{S['test_accuracy_top3']*100:.2f}%",
               f"{S['test_loss']:.4f}", f"{S['macro_f1_score']:.4f}"])],
         [W * 0.25] * 4)
story.append(hl)
story.append(Spacer(1, 3 * mm))
story.append(Paragraph(
    f"The model was trained for all {S['epochs_trained']} epochs. The best validation accuracy of "
    f"<b>{S['best_validation_accuracy']*100:.2f}%</b> was reached at epoch {S['best_validation_epoch']}, and the weights of that "
    f"epoch were restored before the final test evaluation. The lowest validation loss was {S['lowest_validation_loss']:.3f}.", BODY))

# ---------- 1. Dataset ----------
story.append(Paragraph("1 &nbsp; Dataset and Preprocessing", H1))
story.append(Paragraph(
    "CIFAR-10 contains 60,000 colour images of 32×32 pixels in 10 classes (airplane, automobile, bird, cat, deer, dog, "
    "frog, horse, ship, truck), with 6,000 images per class. The 50,000-image training pool was split in a stratified "
    "90/10 manner (seed 42) into <b>45,000 training</b> and <b>5,000 validation</b> images. The official <b>10,000-image test "
    "set</b> was kept untouched until the final evaluation. Pixel values were scaled to [0, 1]. Data augmentation was "
    "applied to the training images only: random horizontal flip, random translation (10%), random rotation (5%) and "
    "random zoom (10%).", BODY))

# ---------- 2. Architecture ----------
story.append(Paragraph("2 &nbsp; Model Architecture", H1))
story.append(Paragraph(
    "A VGG-style network of three convolutional blocks. Every convolution uses 3×3 kernels, He Normal initialisation, "
    "L2 regularisation (1e-4), Batch Normalisation and ReLU. Dropout increases progressively with depth.", BODY))
arch = [hdr(["Stage", "Layers", "Output", "Dropout"]),
        row(["Block 1", "Conv(64) ×2 → MaxPool 2×2", "16×16×64", "0.20"]),
        row(["Block 2", "Conv(128) ×2 → MaxPool 2×2", "8×8×128", "0.30"]),
        row(["Block 3", "Conv(256) ×2 → MaxPool 2×2", "4×4×256", "0.40"]),
        row(["Classifier", "GlobalAveragePooling → Dense(256) + BatchNorm + ReLU → Dropout → Dense(10, Softmax)", "10", "0.50"])]
story.append(tbl(arch, [W * 0.16, W * 0.52, W * 0.17, W * 0.15]))
story.append(Paragraph(
    "Total parameters: <b>1,217,482</b> (trainable 1,215,178; non-trainable 2,304), as reported by the executed model summary.", BODY))

# ---------- 3. Training ----------
story.append(Paragraph("3 &nbsp; Training Configuration", H1))
cfg = [hdr(["Setting", "Value"]),
       row(["Optimizer", "Adam, learning rate 1e-3"]),
       row(["Loss", "Categorical cross-entropy, label smoothing 0.05"]),
       row(["Batch size / Epochs", "64 / 50 (maximum)"]),
       row(["LR schedule", "ReduceLROnPlateau on val_loss (factor 0.5, patience 4, min LR 1e-6)"]),
       row(["Early stopping", "On val_accuracy, patience 10, restore best weights"]),
       row(["Checkpoint", "Best model saved by validation accuracy"])]
story.append(KeepTogether(tbl(cfg, [W * 0.30, W * 0.70], align="LEFT")))
story.append(Paragraph(
    "Training accuracy reached 92.15% by the final epoch while validation accuracy was 87.78% at that epoch; the best "
    "validation accuracy (89.74%) occurred at epoch 48, so early stopping never triggered and the checkpoint of epoch 48 "
    "was used for testing.", BODY))

# ---------- 4. Curves ----------
story.append(Paragraph("4 &nbsp; Training Curves", H1))
for fn, cap in [("training_vs_validation_accuracy.png", "Figure 1 — Training vs. validation accuracy (best epoch annotated)."),
                ("training_vs_validation_loss.png", "Figure 2 — Training vs. validation loss.")]:
    story.append(KeepTogether([Image(os.path.join(OUTS, fn), width=W, height=W * 0.62), Paragraph(cap, CAP)]))
story.append(PageBreak())

# ---------- 5. Test evaluation ----------
story.append(Paragraph("5 &nbsp; Test-Set Evaluation", H1))
story.append(Paragraph(
    f"Evaluated once, after training, on the untouched 10,000-image test set: <b>test loss "
    f"{S['test_loss']:.4f}</b>, <b>Top-1 accuracy {S['test_accuracy_top1']*100:.2f}%</b>, <b>Top-3 accuracy "
    f"{S['test_accuracy_top3']*100:.2f}%</b> and <b>Macro F1-score {S['macro_f1_score']:.4f}</b>.", BODY))
rows = [hdr(["Class", "Precision", "Recall", "F1-Score", "Support"])]
for c in CLASSES:
    m = S["per_class_metrics"][c]
    rows.append(row([c, f"{m['precision']:.4f}", f"{m['recall']:.4f}", f"{m['f1_score']:.4f}", m["support"]]))
pm = S["per_class_metrics"]
rows.append(row(["<b>Macro average</b>", f"<b>{sum(pm[c]['precision'] for c in CLASSES)/10:.4f}</b>",
                 f"<b>{sum(pm[c]['recall'] for c in CLASSES)/10:.4f}</b>", f"<b>{S['macro_f1_score']:.4f}</b>", "<b>10000</b>"]))
story.append(tbl(rows, [W * 0.24, W * 0.19, W * 0.19, W * 0.19, W * 0.19]))
story.append(Paragraph("Table 1 — Per-class precision, recall and F1-score on the test set.", CAP))
story.append(KeepTogether([Image(os.path.join(OUTS, "confusion_matrix.png"), width=W * 0.92, height=W * 0.92),
                           Paragraph("Figure 3 — Normalised confusion matrix (rows: true class, columns: predicted class).", CAP)]))
story.append(PageBreak())

# ---------- 6. Analysis ----------
story.append(Paragraph("6 &nbsp; Analysis and Conclusion", H1))
story.append(Paragraph(
    f"The model misclassifies {total_errors} of the 10,000 test images. Performance is clearly split between vehicles and "
    "animals. The vehicle classes are recognised best — automobile (F1 0.9421), ship (0.9248) and truck (0.9174) — because "
    "their shapes are rigid and distinctive. The animal classes are harder at 32×32 resolution: cat is the weakest class "
    "(F1 0.7882, recall 0.759), followed by dog (F1 0.8227).", BODY))
story.append(Paragraph(
    f"The single largest confusion is dog → cat ({CM[5][3]} images), followed by cat → dog ({CM[3][5]}); together the "
    f"cat↔dog pair accounts for {catdog} errors, i.e. {catdog/total_errors*100:.1f}% of all mistakes. Other notable confusions "
    f"are cat → deer ({CM[3][4]}), airplane → ship ({CM[0][8]}), truck → automobile ({CM[9][1]}) and bird → frog ({CM[2][6]}). "
    "These are all pairs of visually similar classes, which is the expected failure mode for small low-resolution images.", BODY))
story.append(Paragraph(
    f"The gap between the best validation accuracy (89.74%) and the test accuracy (88.45%) is only 1.29 points, and the "
    "Top-3 accuracy of 98.09% shows that the correct class is almost always among the model's top three candidates. "
    "The combination of data augmentation, Batch Normalisation, progressive dropout and label smoothing therefore kept "
    "overfitting limited, and the three-block VGG-style CNN reaches a solid 88.45% Top-1 accuracy on CIFAR-10.", BODY))
story.append(KeepTogether([Image(os.path.join(OUTS, "sample_predictions.png"), width=W, height=W * 0.55),
                           Paragraph("Figure 4 — Sample test predictions: five correct (top) and five misclassified (bottom).", CAP)]))
story.append(Paragraph(
    "Deliverables: executed notebook (CIFAR10_CNN_Project), evaluation_summary.json, the four figures above, and the "
    "saved best model (best_cifar10_cnn.keras, epoch 48 weights).", BODY))

doc.build(story)
print("BUILT")

# Wheat Disease Segmentation with Deep Learning

Pixel-level segmentation of **eight wheat diseases** in real-world photographs, using a U-Net with an ImageNet-pretrained ResNet50 encoder. Built in PyTorch and trained on a single 4 GB laptop GPU.

![Predicted disease regions, one example per class](docs/images/disease_overlays.jpg)

*Model predictions overlaid on test images. These are the best-scoring examples per class; average performance is in the tables below.*

## Highlights

- **57.1% mean IoU** over nine classes (52.9% over the eight diseases alone) and **90.6% pixel accuracy** on 324 held-out images.
- **Ahead of three baselines** trained on the same splits: DeepLabV3+, FPN and a U-Net trained from scratch.
- **Found and fixed a label bug.** Class IDs in the dataset metadata were off by one from the values in the mask files, which stopped the first model from detecting any disease. The mapping is now built from the masks themselves.
- **Handles class imbalance** with class-weighted focal + Dice loss, oversampling, and a lower learning rate for the pretrained encoder.

## Results

| Model | Mean IoU | Mean F1 | Pixel accuracy |
|---|---:|---:|---:|
| **U-Net + ResNet50 (this work)** | **57.1%** | **71.4%** | **90.6%** |
| DeepLabV3+ + ResNet50 | 51.5% | 66.4% | 86.5% |
| FPN + ResNet50 | 47.5% | 62.6% | 83.5% |
| U-Net, no pretraining | 30.6% | 44.2% | 64.5% |

Mean IoU and F1 include the background class. Background dominates the pixels, so IoU is the more informative metric.

The baselines share the data splits, augmentation and optimizer settings, but weight the loss differently: `train_baselines.py` gives the focal term less weight relative to Dice than `train.py` does. Part of the gap may come from that difference.

| Class | IoU | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Background | 0.906 | 0.962 | 0.940 | 0.951 |
| Loose smut | 0.725 | 0.791 | 0.897 | 0.840 |
| Stripe rust | 0.622 | 0.699 | 0.849 | 0.767 |
| Head scab | 0.573 | 0.731 | 0.726 | 0.728 |
| Powdery mildew | 0.564 | 0.669 | 0.781 | 0.721 |
| Leaf rust | 0.539 | 0.795 | 0.626 | 0.701 |
| Septoria blotch | 0.508 | 0.688 | 0.660 | 0.674 |
| Stem rust | 0.373 | 0.509 | 0.582 | 0.543 |
| Bacterial leaf streak | 0.332 | 0.413 | 0.629 | 0.499 |

![Input, ground truth and prediction](docs/images/qualitative.jpg)

<details>
<summary><b>Confusion matrix, training curves and data-size analysis</b></summary>

![Confusion matrix](docs/images/confusion_matrix.jpg)
![Training curves](docs/images/training_curves.jpg)
![IoU against number of training images](docs/images/iou_vs_support.jpg)

</details>

## Method

```mermaid
flowchart LR
    A[RGB image<br/>320 × 320] --> B[ResNet50 encoder<br/>ImageNet weights]
    B --> C[U-Net decoder<br/>skip connections]
    C --> D[9-class<br/>pixel mask]
```

| | |
|---|---|
| Parameters | 32.5 M |
| Loss | Class-weighted focal + Dice, equal weights |
| Optimizer | Adam; learning rate 3e-5 (encoder), 3e-4 (decoder) |
| Schedule | Reduce on plateau, early stopping; best epoch 89 |
| Augmentation | Flips, rotation, shift/scale, colour jitter, elastic transform |
| Hardware | NVIDIA Quadro T2000 (4 GB), batch size 4 |

## Dataset

The images are the wheat subset of [PlantSeg](https://github.com/tqwei05/PlantSeg) ([paper](https://arxiv.org/abs/2409.04038)), a collection of in-the-wild plant disease photographs with pixel masks. The manifests list 1,792 wheat images. The loader skips entries whose files are missing, leaving 1,110 for training, 168 for validation and 324 for testing.

The dataset is not included here. Download it from its authors and arrange it as:

```
data/raw/images/{train,val,test}/*.jpg
data/raw/annotations/{train,val,test}/*.png
```

## Getting started

```bash
git clone https://github.com/Noman-Nom/Wheat_Disease_Segmentation_Deep_Learning-thesis.git
cd Wheat_Disease_Segmentation_Deep_Learning-thesis
python -m venv .venv && source .venv/bin/activate
pip install torch            # choose the build for your GPU at pytorch.org
pip install -r requirements.txt

python src/train.py          # writes checkpoints/best_model.pth
python src/evaluate.py       # metrics and plots in results/
python src/predict_single.py --image leaf.jpg --save prediction.png
```

Trained weights are not included because they exceed GitHub's file size limit, so evaluation and prediction need a model trained with the step above.

## Project structure

```
src/              configuration, dataset, training, evaluation, inference
scripts/          figure generation
data/manifests/   train/val/test splits (wheat and 34 other species)
results/          metrics, training logs and figures
docs/images/      images used in this README
```

`src/config.py` holds the main settings. `src/train_baselines.py` trains the comparison models.

## Limitations and next steps

- Stem rust and bacterial leaf streak are weakest, and are among the classes with the fewest training images.
- Two experiments did not beat the final model on validation IoU (0.549): fine-tuning with copy-paste augmentation (0.473) and adding HSV and LAB colour channels (0.398, 30 epochs).
- The model covers wheat only. Splits for the other species are prepared, but no models have been trained on them.

## Author

**Muhammad Noman** · [GitHub](https://github.com/Noman-Nom)

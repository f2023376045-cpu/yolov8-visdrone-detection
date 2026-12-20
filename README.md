# Small Object Detection with YOLOv8 on VisDrone: Baseline vs Fine-Tuned

AI 375 Computer Vision, Assignment 2
Maryam Irfan - F2023376045

## Overview

This project evaluates whether fine-tuning a YOLOv8 model on drone imagery improves its ability to detect
small objects compared with the original COCO-pretrained model. A YOLOv8n model pretrained on COCO is used
as the baseline, and the same architecture is fine-tuned on the VisDrone-DET training split. Both models are
evaluated on exactly the same test images so that the comparison is fair.

## Dataset

VisDrone2019-DET, downloaded and converted through the Ultralytics dataset utilities (`VisDrone.yaml`).

- Classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
- Split sizes: train 6,471 images, validation 548 images, test-dev 1,610 images
- Images used for the final test evaluation: 1,610
- Preprocessing: annotations converted to YOLO format by Ultralytics, ignored regions removed, images
  resized to 640 px (long side) with the same setting for both models
- The test images were never used for training or for choosing the checkpoint

## Environment

- Python 3.13.16
- Ultralytics 8.4.250
- PyTorch 2.11.0+cu130
- GPU: Tesla T4 (Kaggle)

## Libraries

ultralytics, torch, opencv-python, numpy, pandas, matplotlib, pillow

## Training Setup

Base weights `yolov8n.pt`, 50 epochs, batch size 16, image size 640, optimizer AdamW, learning rate 0.001,
patience 20 epochs, training fraction 1.0 (full training set), random seed 42. The full list of parameters is
in `outputs/training_config.csv`, and the per-epoch training log is in `outputs/training_epoch_log.csv`.

## Results on the Test Split

| Model                    | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference (ms) | FPS    |
|---------------------------|-----------|--------|---------|--------------|-----------------|--------|
| Baseline (raw)            | 0.0241    | 0.1333 | 0.0108  | 0.0052       | 6.00            | 119.08 |
| Baseline (class mapped)   | 0.2099    | 0.0848 | 0.0623  | 0.0330       | 6.00            | 119.08 |
| Fine-tuned                | 0.3863    | 0.2892 | 0.2613  | 0.1448       | 5.91            | 118.60 |

Full discussion of these results, including recall by object size, false positive analysis, and the
sparse versus crowded scene breakdown, is in the technical report (`report/Maryam_Irfan_F2023376045_Technical_Report.pdf`).

## How to Reproduce

1. Open `notebook/Maryam_Irfan_F2023376045.ipynb` on Kaggle (or any machine with a GPU) with internet access
   turned on. The first run downloads about 2 GB of VisDrone data.
2. Run all cells from top to bottom. The random seed is fixed to 42.
3. All settings that can be changed are collected in the configuration cell near the top of the notebook.
   Results can differ slightly between runs on different GPUs.

## Repository Structure

```
Maryam_Irfan_F2023376045/
  README.md
  requirements.txt
  notebook/
    Maryam_Irfan_F2023376045.ipynb       notebook with all outputs retained
  outputs/
    comparison_table.csv                 main comparison table
    per_class_results.csv                per-class scores of the fine-tuned model
    false_positive_analysis.csv          true and false positives at confidence 0.25
    recall_by_object_size.csv            recall for tiny, small, and larger objects
    crowded_vs_sparse.csv                results on sparse and crowded test images
    training_config.csv                  full training configuration
    training_epoch_log.csv               per-epoch training and validation log
    dataset_overview.png                 object size distribution and class counts
    metric_comparison.png                precision, recall, mAP bar chart
    training_curves.png                  training and validation loss and metric curves
    confidence_comparison.png            detection confidence score distributions
    compare_1.png to compare_5.png       ground truth, baseline, and fine-tuned detections
  report/
    Maryam_Irfan_F2023376045_Technical_Report.pdf
```

## Note on Submission Files

The fine-tuned model weights (`best.pt`) are produced when the notebook is run and are not included in this
package. Add `best.pt` to the repository after running the notebook if your submission requires it.

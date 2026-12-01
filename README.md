# Group-Sprint-2
Group Sprint 2 - neural networks on dog datasets

## 2 models for 2 groups: 
1) Find a dog within a photo containing other components, such as people or cats or objects - finetuned YOLO and RF-DETR models trained on COCO dataset
2) What emotion is the dog feeling?

Limitation - we originally wanted to see how well an emotion classifier could classify specific breeds of dog i.e. how good is the classifier at predicting an emotion given a breed and how accurate is my classifier on dog breeds given an emotion. However, we cannot find a dataset that has both emotions and breeds labelled.   

## Team divisions:
- Where da dog at: Mathilde and Max
- What da dog feelin': Anna, Jonty, Bobby

# Repo Structure

```text
Report/
└── Report.pdf

Supplementary/
├── supplementary.ipynb
├── yolo26n.pt
├── dogCOCO/
│   ├── images/
│   │   ├── test/
│   │   └── val/
│   ├── labels/
│   │   ├── val/
│   │   └── val.cache
│   ├── data.yaml
│   └── dataset.yaml
│
├── runs/
│   ├── detect/
│   │   └── yolo26n_dog-3/
│   │       ├── weights/
│   │       ├── args.yaml
│   │       ├── results.csv
│   │       └── results.png
│   │
│   └── rfdetr_nano_dog_only/
│       ├── metrics.csv
│       ├── rfdetr_results.png
│       └── model.pth
│
└── alt/ (VALIDATION RESULTS)
    ├── YOLO_results/
    │   └── validation_analysis/
    │       ├── baseline/
    │       │   ├── box_diagnostics/
    │       │   ├── dog_crops/
    │       │   ├── box_confusion_matrix.png
    │       │   ├── box_iou_results.csv
    │       │   ├── box_metrics_vs_confidence.png
    │       │   ├── confidence_distribution.png
    │       │   ├── confusion_matrix.png
    │       │   ├── image_metrics_vs_confidence.png
    │       │   ├── image_results.csv
    |       |   ├── image Thresholding.png 
    │       │   ├── missed_ground_truth.csv
    │       │   ├── prediction_records.json
    │       │   └── threshold_metrics.csv
    │       │
    │       └── finetuned/
    │           └── (Same structure as baseline)
    │
    └── RFDETR_results/
        └── (Same structure as YOLO_results)
```

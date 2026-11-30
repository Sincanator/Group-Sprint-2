# Group-Sprint-2
Group Sprint 2 - neural networks on dog datasets

## 2 models for 2 groups: 
1) Find a dog within a photo containing other components, such as people or cats or objects
2) What emotion is the dog feeling?

## Datasets
1) Pictures containing dogs, cats, other animals, humans, objects
2) Dog emotion dataset

Limitation - we originally wanted to see how well an emotion classifier could classify specific breeds of dog i.e. how good is the classifier at predicting an emotion given a breed and how accurate is my classifier on dog breeds given an emotion. However, we cannot find a dataset that has both emotions and breeds labelled. 

Testing?

## Prerequisite
Before we begin building the models, we should consider how we measure how well our neural networks classify emotions, such as accuracy or mean squared error etc. Instead of looking at error like we did in the classification sprint where we had true testing data to compare predictions to, here we can look at training loss and accuracy using ROC and in our testing phase looking at the uncertainty of classification: how confidently the model labels the images.  

## Team divisions:
- Where da dog at: Mathilde and Max
- What da dog feelin': Anna, Jonty, Bobby

# Repo Structure
Report/
└── Report.pdf
Supplementary/
├── supplementary.ipynb
├── yolo26n.pt
├── dogCOCO/
    ├── images/
        ├── test/
        └── val/
    ├── labels/
        ├── val/
        └── val.cache
    ├── data.yaml
    └── dataset.yaml
├── runs/
    ├── detect/
        └── yolo26n_dog-3/
            ├── weights/
            ├── args.yaml
            ├── results.csv
            ├── results.png
            ├── Other Images (not necessary)
            └── args.yaml (not necessary)
    └── rfdetr_nano_dog_only/
        ├── metrics.csv
        ├── rfdetr_results.png
        ├── hparams.yaml (not necessary)
        └── INCLUDE .pth MODEL
└── alt/      
    ├── YOLO_results/
        └── validation_analysis/
            ├── baseline/
                ├── box_diagnostics/
                ├── dog_crops/
                ├── box_confusion_matrix.png
                ├── box_iou_results.csv
                ├── box_metrics_vs_confidence.png
                ├── confidence_distribution.png
                ├── confusion_matrix.png
                ├── image_metrics_vs_confidence.png
                ├── image_results.csv
                ├── missed_ground_truth.csv
                ├── prediction_records.json
                └── thresold_metrics.csv
            └── finetuned/
                └── Same as Baseline Results
        
    └── RFDETR_results/
        └── Same as YOLO_results


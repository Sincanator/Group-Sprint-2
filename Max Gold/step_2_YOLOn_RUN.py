## IMPROVEMENTS - Bounding boxes on photos that do contain dogs but bounds a different object than a dog (confidence)
## Classifies cats, cows, wildebeasts, and teddy bears
## Print/display torchvision boundary boxes on validation data in other
## https://visionbrick.com/pipeline-for-training-custom-yolo-object-detection-models/?source=post_page-----e02e710dd152------------------------------------------

import torch
import multiprocessing
from ultralytics import YOLO

def main():

    print("PyTorch version:", torch.__version__)
    print("GPU available:", torch.cuda.is_available())


    if torch.cuda.is_available():
        device = 0
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("Running on CPU")

    data_yaml = "DogCOCO/dataset.yaml"

    base_model = YOLO("yolo26n.pt")

    print("Baseline model classes:")
    print(base_model.names)

    print("Dog class ID:", [
        k for k, v in base_model.names.items()
        if v == "dog"
    ])


    # Load original pretrained weights


    # Fine-tune using your dog-only dataset
    train_results = base_model.train(
        data="DogCOCO/dataset.yaml",

        epochs=50, # 5000 / 100 = 50
        imgsz=640,
        batch=8,

        patience=10,
        workers=0,
        device=device,

        seed=42,

        project="runs/detect",
        name="yolo26n_dog",

        save=True,
        plots=True
    )

    print("Fine-tuning complete!")

    fine_tuned_model = YOLO(
        "runs/detect/yolo26n_dog-3/weights/best.pt"
    )

    print("Fine-tuned model classes:")
    print(fine_tuned_model.names)


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()















# base_model_metrics = base_model.val(
#     data=data_yaml, 
#     imgsz=640, 
#     batch=16, 
#     plots=True, 
#     project="runs/detect",
#     name="base_model_val"
# )

# print("Baseline results:")
# print("mAP50:", base_model_metrics.box.map50)
# print("mAP50-95:", base_model_metrics.box.map)
# print("Precision:", base_model_metrics.box.mp)
# print("Recall:", base_model_metrics.box.mr)

# Given an input, and the dog/multiple dogs can be located,
# crop the image and output the selected object

# 3. Fine-tune for dog detection
# EXTENSIONS - fine tune for blurriness, pixelation, face visibility

# results = model.train(
#     data="DogCOCO/dog.yaml",  # yaml file
#     epochs=50,                # training passes  
#     imgsz=640,                # input resolution
#     batch=8,                  # number of images processed
#     patience=10,              # stops training if validation stops improving
#     workers=4,                # ?
#     device=device,            # GPU selector
#     seed=42,                  # randomiser remover
                                # optimiser?
                                # learning rate?
#     project="runs/detect",    # storage location
#     name="yolo26n_dog",       # name of model
#     save=True
#     plots=True                # creates train and val plots
# )

# print("Fine-tuning complete!")

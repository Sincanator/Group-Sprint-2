import torch
import multiprocessing
from pathlib import Path
from rfdetr import RFDETRNano

def main():
    DATASET_DIR = Path("DogCOCO").resolve()

    OUTPUT_DIR = "runs/rfdetr_nano_dog_only"

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model = RFDETRNano()

    print("RF-DETR Nano loaded")


    model.train(

        dataset_dir=str(DATASET_DIR),

        # Training
        epochs=50,

        # Batch configuration
        batch_size=2,
        grad_accum_steps=4,

        # Resolution: match YOLO
        resolution=640,

        # Optimisation defaults
        # AdamW, lr=0.0001 and
        # encoder lr=0.00015

        # Hardware
        device=device,

        # Reproducibility
        seed=42,


        # Output
        output_dir=OUTPUT_DIR

    )

    print("RF-DETR training complete!")

if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
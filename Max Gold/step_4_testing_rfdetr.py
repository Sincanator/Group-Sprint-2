import csv
import cv2
import math
import time
import numpy as np

from pathlib import Path
from rfdetr import RFDETRNano


# ==================================================
# 1. CONFIGURATION
# ==================================================

TEST_IMAGE_DIR = Path("DogCOCO/images/test")

MODEL_PATH = (
    "runs/rfdetr_nano_dog_only/checkpoint_best_total.pth"
)

OUTPUT_DIR = Path("test_results/RFDETR_nano")
CROP_DIR = OUTPUT_DIR / "dog_crops"

# Selected confidence following validation
OPERATING_CONFIDENCE = 0.50

# Padding applied to each side of bounding box
PADDING = 0.05

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ==================================================
# 2. IDENTIFY DOG CLASS
# ==================================================

def get_dog_class_id(model):

    for class_id, class_name in enumerate(
        model.class_names
    ):

        if str(class_name).lower().strip() == "dog":
            return int(class_id)

    raise ValueError(
        "Dog class not found in RF-DETR model"
    )


# ==================================================
# 3. DOG DETECTION
# ==================================================

def detect_dogs_t(
    model,
    image_path,
    dog_class_id,
    confidence
):

    # Run RF-DETR inference at chosen confidence
    result = model.predict(
        images=str(image_path),
        threshold=confidence
    )

    predictions = []

    if result is not None and len(result) > 0:

        coordinates = np.asarray(result.xyxy)
        confidences = np.asarray(result.confidence)
        class_ids = np.asarray(result.class_id)

        for box, score, class_id in zip(
            coordinates,
            confidences,
            class_ids
        ):

            # Retain only dog predictions
            if int(class_id) != dog_class_id:
                continue

            predictions.append({
                "box": box.tolist(),
                "confidence": float(score)
            })

    return predictions


# ==================================================
# 4. CROP AND SAVE DETECTED DOGS
# ==================================================

def crop_dogs_from_image_t(
    image_path,
    predictions,
    output_folder,
    padding=0.05
):

    # No accepted predictions
    if not predictions:
        return []

    image_path = Path(image_path)
    output_folder = Path(output_folder)

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Read original image
    original_image = cv2.imread(str(image_path))

    if original_image is None:
        raise ValueError(
            f"Could not read {image_path}"
        )

    height, width = original_image.shape[:2]

    saved_crops = []

    for dog_number, pred in enumerate(
        predictions,
        start=1
    ):

        x1, y1, x2, y2 = pred["box"]

        score = pred["confidence"]

        # Calculate bounding-box dimensions
        box_width = x2 - x1
        box_height = y2 - y1

        # Calculate proportional padding
        pad_x = box_width * padding
        pad_y = box_height * padding

        # Expand and clip bounding box
        left = max(
            0,
            math.floor(x1 - pad_x)
        )

        top = max(
            0,
            math.floor(y1 - pad_y)
        )

        right = min(
            width,
            math.ceil(x2 + pad_x)
        )

        bottom = min(
            height,
            math.ceil(y2 + pad_y)
        )

        # Reject invalid bounding boxes
        if right <= left or bottom <= top:
            continue

        # Extract individual dog crop
        dog_crop = original_image[
            top:bottom,
            left:right
        ]

        if dog_crop.size == 0:
            continue

        # Create filename
        crop_filename = (
            f"{image_path.stem}_"
            f"dog_{dog_number}_"
            f"{score:.3f}.jpg"
        )

        crop_path = output_folder / crop_filename

        # Save cropped image
        success = cv2.imwrite(
            str(crop_path),
            dog_crop
        )

        if not success:
            raise IOError(
                f"Could not save {crop_path}"
            )

        saved_crops.append(str(crop_path))

    return saved_crops


# ==================================================
# 5. PROCESS TESTING DATASET
# ==================================================

def process_testing_images():

    # Create output directories
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CROP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Retrieve testing images
    image_paths = sorted(
        p for p in TEST_IMAGE_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise ValueError("No testing images found")

    print("Testing images:", len(image_paths))

    # Load selected model once
    model = RFDETRNano.from_checkpoint(
        MODEL_PATH
    )

    dog_class_id = get_dog_class_id(model)

    print("Model:", MODEL_PATH)
    print("Dog class ID:", dog_class_id)
    print("Operating confidence:", OPERATING_CONFIDENCE)

    records = []

    accepted_images = 0
    rejected_images = 0
    total_crops = 0

    # Process each testing image
    for i, image_path in enumerate(
        image_paths,
        start=1
    ):

        total_start = time.perf_counter()

        # ------------------------------------------
        # A. DOG DETECTION
        # ------------------------------------------

        detection_start = time.perf_counter()

        predictions = detect_dogs_t(
            model=model,
            image_path=image_path,
            dog_class_id=dog_class_id,
            confidence=OPERATING_CONFIDENCE
        )

        detection_time = (
            time.perf_counter() - detection_start
        )

        # Maximum accepted dog confidence
        max_confidence = max(
            (p["confidence"] for p in predictions),
            default=0.0
        )

        # ------------------------------------------
        # B. DOG CROPPING
        # ------------------------------------------

        if predictions:

            cropping_start = time.perf_counter()

            saved_crops = crop_dogs_from_image_t(
                image_path=image_path,
                predictions=predictions,
                output_folder=CROP_DIR,
                padding=PADDING
            )

            cropping_time = (
                time.perf_counter() - cropping_start
            )

            accepted_images += 1

            status = (
                "DOG DETECTED"
                if saved_crops
                else "CROP FAILED"
            )

        else:

            saved_crops = []
            cropping_time = 0.0

            rejected_images += 1

            status = "NO DOG DETECTED"

        total_time = (
            time.perf_counter() - total_start
        )

        total_crops += len(saved_crops)

        # ------------------------------------------
        # C. STORE RESULTS
        # ------------------------------------------

        records.append({

            "image": image_path.name,

            "status": status,

            "operating_confidence":
                OPERATING_CONFIDENCE,

            "max_dog_confidence":
                max_confidence,

            "number_of_detections":
                len(predictions),

            "number_of_crops":
                len(saved_crops),

            "detection_time_ms":
                detection_time * 1000,

            "cropping_time_ms":
                cropping_time * 1000,

            "total_time_ms":
                total_time * 1000,

            "crops":
                "; ".join(saved_crops)

        })

        # Print image processing results
        print(
            f"{i}/{len(image_paths)} | "
            f"{image_path.name} | "
            f"{status} | "
            f"Crops: {len(saved_crops)} | "
            f"Detection: {detection_time * 1000:.2f} ms | "
            f"Cropping: {cropping_time * 1000:.2f} ms"
        )

    # ==============================================
    # 6. EXPORT TESTING RESULTS
    # ==============================================

    csv_path = OUTPUT_DIR / "testing_results.csv"

    with open(
        csv_path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    # ==============================================
    # 7. SUMMARY
    # ==============================================

    print("\nTESTING COMPLETE")

    print("Total images processed:", len(records))
    print("Accepted images:", accepted_images)
    print("Rejected images:", rejected_images)
    print("Total saved crops:", total_crops)

    print("Crops saved to:", CROP_DIR)
    print("Results saved to:", csv_path)


# ==================================================
# 8. EXECUTE TESTING
# ==================================================

if __name__ == "__main__":

    process_testing_images()
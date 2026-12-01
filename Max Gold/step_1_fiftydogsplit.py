import fiftyone as fo
import fiftyone.zoo as foz

from fiftyone import ViewField as F

# Number of images
N_TRAIN_DOGS = 4000

# Load dog-containing COCO training images
train_dogs = foz.load_zoo_dataset(
    "coco-2017",

    split="train",

    classes=["dog"],

    only_matching=True,

    max_samples=N_TRAIN_DOGS,

    shuffle=True,

    seed=42,

    dataset_name="coco_train_dog_positive",

    persistent=True
)

print("Dog-positive training images:", len(train_dogs))

# Load a random pool of 1,000 training images
train_candidates = foz.load_zoo_dataset(
    "coco-2017",

    split="train",

    max_samples=20000,

    shuffle=True,

    seed=100,

    dataset_name="coco_train_candidates",

    persistent=True
)
# Find images with zero dog detections
train_negative_pool = train_candidates.match(
    F("ground_truth.detections")
    .filter(F("label") == "dog")
    .length() == 0
)

print("Available negative images:", len(train_negative_pool))
N_TRAIN_NEGATIVE = 1000

if len(train_negative_pool) < N_TRAIN_NEGATIVE:
    raise ValueError(
        "Not enough negative images. "
        "Increase the candidate pool."
    )

train_negatives = train_negative_pool.take(
    N_TRAIN_NEGATIVE,
    seed=42
)
# Retain only dog annotations.
# Since these samples contain no dogs, their labels become empty.
train_negatives = train_negatives.filter_labels(
    "ground_truth",
    F("label") == "dog",
    only_matches=False
)

# Positive validation examples
val_dogs = foz.load_zoo_dataset(
    "coco-2017",
    split="validation",
    classes=["dog"],
    only_matching=True,
    max_samples=800,
    shuffle=True,
    seed=43,
    dataset_name="coco_val_dog_positive",
    persistent=True
)

# Random pool of validation images
val_candidates = foz.load_zoo_dataset(
    "coco-2017",
    split="validation",
    max_samples=2000,
    shuffle=True,
    seed=101,
    dataset_name="coco_val_candidates",
    persistent=True
)

# Find images without dogs
val_negative_pool = val_candidates.match(
    F("ground_truth.detections")
    .filter(F("label") == "dog")
    .length() == 0
)
# 177 images containing only dogs
 
N_VAL_NEGATIVE = 200

if len(val_negative_pool) < N_VAL_NEGATIVE:
    raise ValueError(
        "Increase validation candidate pool."
    )

val_negatives = val_negative_pool.take(
    N_VAL_NEGATIVE,
    seed=43
)

# Remove non-dog annotations
val_negatives = val_negatives.filter_labels(
    "ground_truth",
    F("label") == "dog",
    only_matches=False
)

# Tag training and validation images
train_dogs.tag_samples("train")
train_negatives.tag_samples("train")

val_dogs.tag_samples("val")
val_negatives.tag_samples("val")

# Create combined dataset
combined = train_dogs.clone(
    name="dog_coco_selected"
)

# Add negative training images
combined.merge_samples(train_negatives)

# Add positive validation images
combined.merge_samples(val_dogs)

# Add negative validation images
combined.merge_samples(val_negatives)

print(combined.count_sample_tags())

print("Total images:", len(combined))

session = fo.launch_app(combined)



EXPORT_DIR = "DogCOCO"

# Export training and validation splits
for split in ["train", "val"]:

    split_view = combined.match_tags(split)

    split_view.export(

        export_dir=EXPORT_DIR,

        dataset_type=fo.types.YOLOv5Dataset,

        label_field="ground_truth",

        split=split,

        classes=["dog"]
    )

print("YOLO dataset exported!")
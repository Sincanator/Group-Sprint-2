from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD CSV
# ==========================================

OUTPUT_DIR = Path("alt/YOLO_results/validation_analysis/finetuned")
#OUTPUT_DIR = Path("alt/RFDETR_results/validation_analysis/baseline")
#OUTPUT_DIR = Path("alt/YOLO_results/validation_analysis/finetuned")
#OUTPUT_DIR = Path("alt/YOLO_results/validation_analysis/baseline")
csv_path = (
    "alt/YOLO_results/validation_analysis/finetuned/threshold_metrics.csv"
)

# csv_path = (
#     "alt/RFDETR_results/validation_analysis/baseline/threshold_metrics.csv"
# )

# csv_path = (
#     "alt/YOLO_results/validation_analysis/finetuned/threshold_metrics.csv"
# )

# csv_path = (
#     "alt/YOLO_results/validation_analysis/baseline/threshold_metrics.csv"
# )

df = pd.read_csv(csv_path)

df = df.sort_values("threshold")

level="image"
#level="box"

# ==========================================
# 2. CALCULATE PERFORMANCE METRICS
# ==========================================

df["precision"] = (
    df[f"{level}_TP"] /
    (df[f"{level}_TP"] + df[f"{level}_FP"]).replace(0, float("nan"))
)

df["recall"] = (
    df[f"{level}_TP"] /
    (df[f"{level}_TP"] + df[f"{level}_FN"]).replace(0, float("nan"))
)

if level!="box":
    df["specificity"] = (
        df[f"{level}_TN"] /
        (df[f"{level}_TN"] + df[f"{level}_FP"]).replace(0, float("nan"))
    )

df["f1"] = (
    2 * df["precision"] * df["recall"] /
    (df["precision"] + df["recall"])
)


# ==========================================
# 3. IDENTIFY TWO THRESHOLDS
# ==========================================

# Threshold with highest F1
best_f1 = df.loc[df["f1"].idxmax()]

if level!="box":
    # Threshold achieving at least 95% specificity,
    # with the highest possible recall
    target_specificity = 0.95

    eligible = df[
        df["specificity"] >= target_specificity
    ]

    best_specificity = eligible.sort_values(
        ["recall", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    print("\nBEST THRESHOLD WITH 95% SPECIFICITY")
    print(best_specificity)

print("\nBEST F1 THRESHOLD")
print(best_f1)




# ==========================================
# 4. CREATE COMBINED GRAPH
# ==========================================

fig, ax1 = plt.subplots(figsize=(13, 7))

# PRIMARY Y AXIS: confusion matrix counts

ax1.plot(
    df["threshold"],
    df[f"{level}_TP"],
    marker="o",
    label="True Positives (TP)"
)

ax1.plot(
    df["threshold"],
    df[f"{level}_FP"],
    marker="o",
    label="False Positives (FP)"
)

if level!="box":
    ax1.plot(
        df["threshold"],
        df[f"{level}_TN"],
        marker="o",
        label="True Negatives (TN)"
    )

ax1.plot(
    df["threshold"],
    df[f"{level}_FN"],
    marker="o",
    label="False Negatives (FN)"
)

ax1.set_xlabel(
    "Confidence Threshold",
    fontsize=12
)

ax1.set_ylabel(
    "Number of Images",
    fontsize=12
)

ax1.set_xlim(0, 1)
ax1.set_ylim(bottom=0)

ax1.set_xticks(df["threshold"])

ax1.grid(True, alpha=0.3)


# SECONDARY Y AXIS: performance metrics

ax2 = ax1.twinx()

ax2.plot(
    df["threshold"],
    df["precision"] * 100,
    linestyle="--",
    marker="s",
    label="Precision (%)"
)

ax2.plot(
    df["threshold"],
    df["recall"] * 100,
    linestyle="--",
    marker="s",
    label="Recall (%)"
)

if level!="box":
    ax2.plot(
        df["threshold"],
        df["specificity"] * 100,
        linestyle="--",
        marker="s",
        label="Specificity (%)"
    )

ax2.plot(
    df["threshold"],
    df["f1"] * 100,
    linestyle="--",
    marker="s",
    label="F1 (%)"
)

ax2.set_ylabel(
    "Performance (%)",
    fontsize=12
)

ax2.set_ylim(0, 105)


# ==========================================
# 5. HIGHLIGHT OPTIMAL THRESHOLDS
# ==========================================

ax1.axvline(
    best_f1["threshold"],
    linestyle=":",
    linewidth=2,
    label=f"Best F1: {best_f1['threshold']:.2f}"
)

if level!="box":
    ax1.axvline(
        best_specificity["threshold"],
        linestyle="-.",
        linewidth=2,
        label=(
            f"95% specificity target: "
            f"{best_specificity['threshold']:.2f}"
        )
    )   


# ==========================================
# 6. COMBINE LEGENDS
# ==========================================

lines1, labels1 = ax1.get_legend_handles_labels()

lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="center left",
    bbox_to_anchor=(1.12, 0.5)
)


# ==========================================
# 7. FINISH GRAPH
# ==========================================

plt.title(
    "Finetuned YOLO: "
    f"{level} Confidence Threshold Analysis",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / f"{level} Thresholding.png",
    dpi=300
)

plt.show()

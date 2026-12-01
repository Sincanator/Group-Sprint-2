from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter1d


def plot_rfdetr_results(csv_path, output_path):

    data = pd.read_csv(csv_path)

    columns = [
        "train/loss_giou",
        "train/loss_ce",
        "train/loss_bbox",
        "val/precision",
        "val/recall",
        "train/loss",
        "val/F1",
        "val/mAP_75",
        "val/mAP_50",
        "val/mAP_50_95"
    ]

    # Combine training and validation records by epoch.
    epochs = data.groupby("epoch", sort=True)[columns].last()

    # Convert zero-indexed epochs to one-indexed epochs.
    x = epochs.index.to_numpy() + 1

    fig, axes = plt.subplots(
        2, 5,
        figsize=(16, 8),
        tight_layout=True
    )

    for ax, column in zip(axes.flat, columns):

        y = epochs[column].to_numpy(dtype=float)

        valid = epochs[column].notna().to_numpy()

        ax.plot(
            x[valid],
            y[valid],
            marker="o",
            markersize=5,
            linewidth=2,
            label="results"
        )

        ax.plot(
            x[valid],
            gaussian_filter1d(y[valid], sigma=3),
            linestyle=":",
            linewidth=2,
            label="smooth"
        )

        ax.set_title(column)

    axes[0, 1].legend()

    fig.savefig(output_path, dpi=200)

    plt.close(fig)


plot_rfdetr_results(
    Path("runs/rfdetr_nano_dog_only/metrics.csv"),
    Path("runs/rfdetr_nano_dog_only/rfdetr_results.png")
)
#!/usr/bin/env python3
"""Plot training curves from a saved finetune training_history.json."""

import argparse
import json
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Plot VGGT-Omega finetune training curves")
    parser.add_argument(
        "history",
        type=str,
        help="Path to training_history.json or a finetune output directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output PNG path. Defaults to <history_dir>/training_curves.png",
    )
    return parser.parse_args()


def resolve_history_path(path: str) -> str:
    if os.path.isdir(path):
        path = os.path.join(path, "training_history.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"training history not found: {path}")
    return path


def plot_training_curves(history: dict, output_path: str) -> None:
    import matplotlib.pyplot as plt

    train_history = history.get("train", [])
    val_history = history.get("val", [])
    if not train_history:
        raise ValueError("history has no train entries")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("VGGT-Omega nuScenes Fine-tuning Curves", fontsize=14)

    train_epochs = [item["epoch"] for item in train_history]
    ax = axes[0, 0]
    for key, label in (
        ("total_loss", "Total"),
        ("pose_loss", "Pose"),
        ("depth_loss", "Depth"),
    ):
        values = [item.get(key) for item in train_history]
        if any(v is not None for v in values):
            ax.plot(train_epochs, values, marker="o", label=label)
    ax.set_title("Train Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()

    val_epochs = [item["epoch"] for item in val_history]
    ax = axes[0, 1]
    for key, label in (
        ("AbsRel", "AbsRel"),
        ("RMSE", "RMSE"),
        ("RMSE_log", "RMSE log"),
    ):
        values = [item.get(key) for item in val_history]
        if val_history and any(v is not None for v in values):
            ax.plot(val_epochs, values, marker="o", label=label)
    ax.set_title("Validation Depth Error")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    for key, label in (
        ("Rot_Error_Mean", "Rot mean"),
        ("Rot_Error_Median", "Rot median"),
    ):
        values = [item.get(key) for item in val_history]
        if val_history and any(v is not None for v in values):
            ax.plot(val_epochs, values, marker="o", label=label)
    ax.set_title("Validation Rotation Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Degrees")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    for key, label in (
        ("Trans_Error_Mean", "Trans mean"),
        ("Trans_Error_Median", "Trans median"),
    ):
        values = [item.get(key) for item in val_history]
        if val_history and any(v is not None for v in values):
            ax.plot(val_epochs, values, marker="o", label=label)
    ax.set_title("Validation Translation Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Meters")
    ax.grid(True, alpha=0.25)
    ax.legend()

    for ax in axes.flat:
        if not ax.has_data():
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    history_path = resolve_history_path(args.history)
    output_path = args.output
    if output_path is None:
        output_path = os.path.join(os.path.dirname(history_path), "training_curves.png")

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    plot_training_curves(history, output_path)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()

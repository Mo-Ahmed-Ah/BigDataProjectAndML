# ==============================================================================
# project/utils/visualization.py
# ==============================================================================
import os
import json
import matplotlib.pyplot as plt
import config


def plot_training_history():
    """Plots Accuracy, Loss, and Top-3 Accuracy from training history JSON."""
    print("[VISUALIZATION] Plotting training metrics...")

    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")
    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history["loss"]) + 1)

    # Create a 2x2 subplot grid
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Accuracy
    axes[0, 0].plot(epochs, history["accuracy"], "bo-", label="Train Accuracy")
    axes[0, 0].plot(epochs, history["val_accuracy"], "ro-", label="Val Accuracy")
    axes[0, 0].set_title("Model Accuracy")
    axes[0, 0].set_xlabel("Epochs")
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Plot 2: Loss
    axes[0, 1].plot(epochs, history["loss"], "bo-", label="Train Loss")
    axes[0, 1].plot(epochs, history["val_loss"], "ro-", label="Val Loss")
    axes[0, 1].set_title("Model Loss")
    axes[0, 1].set_xlabel("Epochs")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Plot 3: Top-3 Accuracy
    axes[1, 0].plot(
        epochs, history["top_3_accuracy"], "go-", label="Train Top-3 Accuracy"
    )
    axes[1, 0].plot(
        epochs, history["val_top_3_accuracy"], "mo-", label="Val Top-3 Accuracy"
    )
    axes[1, 0].set_title("Model Top-3 Accuracy")
    axes[1, 0].set_xlabel("Epochs")
    axes[1, 0].set_ylabel("Top-3 Accuracy")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Hide the 4th subplot (empty)
    axes[1, 1].axis("off")

    plt.tight_layout()
    save_path = os.path.join(config.OUTPUT_DIR, "training_metrics.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[VISUALIZATION] Training metrics plot saved to {save_path}")

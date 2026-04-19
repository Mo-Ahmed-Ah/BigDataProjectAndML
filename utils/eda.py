# ==============================================================================
# project/utils/eda.py
# ==============================================================================
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import config


def plot_class_distribution():
    """Plots the distribution of images across all 38 classes."""
    print("[EDA] Generating class distribution plots...")

    # Get class counts from training directory
    class_counts = {}
    for class_name in os.listdir(config.TRAIN_DIR):
        class_dir = os.path.join(config.TRAIN_DIR, class_name)
        if os.path.isdir(class_dir):
            class_counts[class_name] = len(os.listdir(class_dir))

    # Sort by count
    class_counts = dict(
        sorted(class_counts.items(), key=lambda item: item[1], reverse=False)
    )

    plt.figure(figsize=(12, 18))
    sns.barplot(
        x=list(class_counts.values()), y=list(class_counts.keys()), palette="viridis"
    )
    plt.title("Training Set: Image Count per Class", fontsize=16)
    plt.xlabel("Number of Images", fontsize=14)
    plt.ylabel("Class Name", fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(config.OUTPUT_DIR, "class_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[EDA] Class distribution plot saved to {save_path}")


def plot_sample_images(train_generator):
    """Plots a grid of sample images from the training set."""
    print("[EDA] Generating sample images grid...")

    images, labels = next(train_generator)
    class_indices = train_generator.class_indices
    # Invert dictionary to map index to class name
    idx_to_class = {v: k for k, v in class_indices.items()}

    plt.figure(figsize=(16, 16))
    for i in range(min(16, config.BATCH_SIZE)):
        ax = plt.subplot(4, 4, i + 1)
        plt.imshow(images[i])
        true_label_idx = labels[i].argmax()
        plt.title(idx_to_class[true_label_idx], fontsize=10)
        plt.axis("off")

    plt.suptitle("Sample Training Images", fontsize=16)
    plt.tight_layout()

    save_path = os.path.join(config.OUTPUT_DIR, "sample_training_images.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[EDA] Sample images grid saved to {save_path}")

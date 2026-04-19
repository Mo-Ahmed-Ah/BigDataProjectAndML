# ==============================================================================
# project/evaluation/per_class_analysis.py
# ==============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import config


def run_per_class_analysis(model, test_generator):
    """Calculates per-class metrics, saves CSV, and plots performance highlighting weak classes."""
    print("\n[ANALYSIS] Running Per-Class Analysis...")

    test_generator.reset()
    y_true = test_generator.classes
    class_names = list(test_generator.class_indices.keys())

    # Predictions
    steps = np.ceil(test_generator.samples / test_generator.batch_size)
    y_pred_probs = model.predict(test_generator, steps=steps, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Calculate metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, zero_division=0
    )

    # Per class accuracy calculation
    per_class_acc = []
    for cls_idx in range(len(class_names)):
        cls_mask = y_true == cls_idx
        cls_true = y_true[cls_mask]
        cls_pred = y_pred[cls_mask]
        if len(cls_true) > 0:
            per_class_acc.append(accuracy_score(cls_true, cls_pred))
        else:
            per_class_acc.append(0.0)

    # Create DataFrame
    df_metrics = pd.DataFrame(
        {
            "Class_Name": class_names,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Accuracy": per_class_acc,
            "Support": support,
        }
    )

    # Save CSV
    csv_path = os.path.join(config.OUTPUT_DIR, "per_class_accuracy.csv")
    df_metrics.to_csv(csv_path, index=False)
    print(f"[ANALYSIS] Per-class metrics saved to {csv_path}")

    # Plotting
    plt.figure(figsize=(16, 10))

    # Sort by F1-score for better visualization
    df_sorted = df_metrics.sort_values("F1-Score", ascending=True)

    colors = ["#e74c3c" if f1 < 0.85 else "#2ecc71" for f1 in df_sorted["F1-Score"]]

    bars = plt.barh(df_sorted["Class_Name"], df_sorted["F1-Score"], color=colors)
    plt.xlabel("F1-Score", fontsize=14)
    plt.title(
        "Per-Class Performance (F1-Score)\nRed indicates weak classes (F1 < 0.85)",
        fontsize=16,
    )
    plt.xlim(0, 1.1)

    # Add text labels
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width + 0.01,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.2f}",
            ha="left",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    plot_path = os.path.join(config.OUTPUT_DIR, "per_class_performance.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[ANALYSIS] Per-class performance plot saved to {plot_path}")

    # Highlight weak classes in logs
    weak_classes = df_metrics[df_metrics["F1-Score"] < 0.85]
    if not weak_classes.empty:
        print("\n[ANALYSIS] ⚠️ WEAK CLASSES DETECTED (F1-Score < 0.85):")
        for _, row in weak_classes.iterrows():
            print(
                f"         - {row['Class_Name']} (F1: {row['F1-Score']:.3f}, Support: {int(row['Support'])})"
            )
    else:
        print("\n[ANALYSIS] ✅ All classes have F1-Score >= 0.85. Model is robust.")

# ==============================================================================
# project/evaluation/evaluate.py
# ==============================================================================
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import config
from utils.predictor import predict_image


def evaluate_and_analyze(model, val_generator, test_generator):
    """Runs evaluation on validation and test sets, generates reports and matrices."""
    print("\n" + "=" * 60)
    print("STARTING EVALUATION PHASE")
    print("=" * 60)

    datasets = {"Validation": val_generator, "Test (Unseen)": test_generator}

    for name, generator in datasets.items():
        print(f"\n[EVAL] Evaluating on {name} Set...")

        # Get true labels and filenames
        generator.reset()
        y_true = generator.classes
        class_names = list(generator.class_indices.keys())

        # Predict
        steps = np.ceil(generator.samples / generator.batch_size)
        y_pred_probs = model.predict(generator, steps=steps, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # 1. Classification Report
        report = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )
        report_str = classification_report(y_true, y_pred, target_names=class_names)

        report_path = os.path.join(
            config.OUTPUT_DIR,
            f"{name.lower().replace(' ', '_')}_classification_report.txt",
        )
        with open(report_path, "w") as f:
            f.write(f"Classification Report - {name} Set\n")
            f.write("=" * 60 + "\n\n")
            f.write(report_str)
        print(f"[EVAL] {name} classification report saved.")

        # 2. Confusion Matrices
        cm = confusion_matrix(y_true, y_pred)

        # Normal Confusion Matrix
        plt.figure(figsize=(20, 18))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.title(f"{name} Set - Confusion Matrix", fontsize=16)
        plt.ylabel("True Label", fontsize=14)
        plt.xlabel("Predicted Label", fontsize=14)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        cm_path = os.path.join(
            config.OUTPUT_DIR, f"{name.lower().replace(' ', '_')}_confusion_matrix.png"
        )
        plt.savefig(cm_path, dpi=300)
        plt.close()

        # Normalized Confusion Matrix
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        plt.figure(figsize=(20, 18))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Greens",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.title(f"{name} Set - Normalized Confusion Matrix", fontsize=16)
        plt.ylabel("True Label", fontsize=14)
        plt.xlabel("Predicted Label", fontsize=14)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        cm_norm_path = os.path.join(
            config.OUTPUT_DIR,
            f"{name.lower().replace(' ', '_')}_normalized_confusion_matrix.png",
        )
        plt.savefig(cm_norm_path, dpi=300)
        plt.close()
        print(f"[EVAL] {name} confusion matrices saved.")

    # Special focus on Test Set for main outputs requested in prompt
    test_generator.reset()
    y_true_test = test_generator.classes
    y_pred_probs_test = model.predict(
        test_generator,
        steps=np.ceil(test_generator.samples / test_generator.batch_size),
    )
    y_pred_test = np.argmax(y_pred_probs_test, axis=1)

    # Save generic reports to root outputs as requested
    report_str_test = classification_report(
        y_true_test, y_pred_test, target_names=class_names
    )
    with open(os.path.join(config.OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report_str_test)

    cm_test = confusion_matrix(y_true_test, y_pred_test)
    plt.figure(figsize=(20, 18))
    sns.heatmap(
        cm_test,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Test Set - Confusion Matrix", fontsize=16)
    plt.ylabel("True Label", fontsize=14)
    plt.xlabel("Predicted Label", fontsize=14)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()

    # 3. Sample Predictions Plot
    plot_sample_predictions(model, test_generator)


def plot_sample_predictions(model, test_generator):
    """Plots a grid of sample predictions with confidence percentages."""
    print("[EVAL] Generating sample predictions plot...")

    test_generator.reset()
    images, labels = next(test_generator)
    class_indices = test_generator.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}

    plt.figure(figsize=(16, 16))
    for i in range(min(16, config.BATCH_SIZE)):
        ax = plt.subplot(4, 4, i + 1)
        plt.imshow(images[i])

        # Use predictor utility
        result = predict_image(model, images[i])
        true_label_idx = labels[i].argmax()
        true_label = idx_to_class[true_label_idx]

        color = "green" if result["predicted_class"] == true_label else "red"
        plt.title(
            f"True: {true_label}\nPred: {result['predicted_class']}\nConf: {result['confidence']:.2f}%",
            fontsize=9,
            color=color,
        )
        plt.axis("off")

    plt.suptitle("Sample Predictions on Unseen Test Set", fontsize=16, y=1.02)
    plt.tight_layout()

    save_path = os.path.join(config.OUTPUT_DIR, "sample_predictions.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[EVAL] Sample predictions saved to {save_path}")

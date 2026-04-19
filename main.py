# ==============================================================================
# project/main.py
# ==============================================================================
import os
import sys

# Add project root to path for clean imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from setup.setup_environment import run_setup
from data.data_pipeline import verify_directories, build_generators
from utils.eda import plot_class_distribution, plot_sample_images
from model.build_model import build_model
from training.trainer import train_model
from utils.visualization import plot_training_history
from evaluation.evaluate import evaluate_and_analyze
from evaluation.per_class_analysis import run_per_class_analysis


def main():
    print("\n" + "=" * 60)
    print(" PLANT DISEASE DETECTION - PRODUCTION PIPELINE")
    print("=" * 60 + "\n")

    # ---------------------------------------------------------
    # STEP 1: Environment Setup
    # ---------------------------------------------------------
    run_setup()

    # ---------------------------------------------------------
    # STEP 2: Data Pipeline
    # ---------------------------------------------------------
    verify_directories()
    train_gen, val_gen, test_gen = build_generators()

    # ---------------------------------------------------------
    # STEP 3: EDA
    # ---------------------------------------------------------
    plot_class_distribution()
    plot_sample_images(train_gen)

    # ---------------------------------------------------------
    # STEP 4: Model Building
    # ---------------------------------------------------------
    model = build_model()

    # ---------------------------------------------------------
    # STEP 5 & 6: Callbacks & Chunk Training
    # ---------------------------------------------------------
    trained_model = train_model(model, train_gen, val_gen)

    # ---------------------------------------------------------
    # STEP 7: Visualization
    # ---------------------------------------------------------
    if os.path.exists(os.path.join(config.OUTPUT_DIR, "training_history.json")):
        plot_training_history()

    # ---------------------------------------------------------
    # STEP 8, 9, 11: Evaluation & Confusion Matrix & Predictions
    # ---------------------------------------------------------
    # Load the absolute BEST model for evaluation, not the final one
    best_model_path = os.path.join(config.OUTPUT_DIR, "best_model.h5")
    if os.path.exists(best_model_path):
        from tensorflow.keras.models import load_model

        eval_model = load_model(best_model_path)
        print("\n[MAIN] Loaded best_model.h5 for final evaluation.")

        evaluate_and_analyze(eval_model, val_gen, test_gen)

        # ---------------------------------------------------------
        # STEP 10: Per-Class Analysis
        # ---------------------------------------------------------
        run_per_class_analysis(eval_model, test_gen)
    else:
        print("\n[MAIN] WARNING: best_model.h5 not found. Skipping evaluation.")

    print("\n" + "=" * 60)
    print(" PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
    print(f" Check the '{config.OUTPUT_DIR}' folder for all artifacts.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[MAIN] Process manually interrupted by user.")
    except Exception as e:
        print(f"\n[MAIN] Fatal Error: {e}")
        import traceback

        traceback.print_exc()

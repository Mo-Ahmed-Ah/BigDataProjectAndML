# ==============================================================================
# project/training/callbacks.py
# ==============================================================================
import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import config


def get_callbacks():
    """Returns a list of Keras callbacks for training."""
    print("[CALLBACKS] Configuring training callbacks...")

    callbacks = [
        # Save the best model based on validation accuracy
        ModelCheckpoint(
            filepath=os.path.join(config.OUTPUT_DIR, "best_model.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        # Stop training early if validation accuracy doesn't improve
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    return callbacks

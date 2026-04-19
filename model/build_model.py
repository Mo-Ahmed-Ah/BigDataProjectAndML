# ==============================================================================
# project/model/build_model.py
# ==============================================================================
import json
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import TopKCategoricalAccuracy
import config


def build_model():
    """Builds the Transfer Learning model using EfficientNetB0."""
    print("[MODEL] Building EfficientNetB0 based model...")

    # Load Pre-trained Base Model
    base_model = EfficientNetB0(
        weights="imagenet", include_top=False, input_shape=config.INPUT_SHAPE
    )

    # Freeze the base model
    base_model.trainable = False
    print("[MODEL] Base model layers frozen.")

    # Add Custom Classifier Head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)

    x = Dense(512, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Final Output Layer
    predictions = Dense(config.NUM_CLASSES, activation="softmax", name="output_layer")(
        x
    )

    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile Model
    model.compile(
        optimizer=Adam(learning_rate=config.INITIAL_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy", TopKCategoricalAccuracy(k=3, name="top_3_accuracy")],
    )

    # Save model architecture info
    model_info = {
        "input_shape": list(config.INPUT_SHAPE),
        "num_classes": config.NUM_CLASSES,
        "base_model": "EfficientNetB0",
        "trainable_params": int(
            sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        ),
        "non_trainable_params": int(
            sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
        ),
    }
    info_path = os.path.join(config.OUTPUT_DIR, "model_info.json")
    # Fix: need os import at top, but let's just use config path properly
    with open(os.path.join(config.OUTPUT_DIR, "model_info.json"), "w") as f:
        json.dump(model_info, f, indent=4)

    print(f"[MODEL] Model compiled successfully.")
    print(f"[MODEL] Trainable parameters: {model_info['trainable_params']:,}")
    print(f"[MODEL] Non-trainable parameters: {model_info['non_trainable_params']:,}")

    return model


# Added missing import for os in this file scope logic
import os

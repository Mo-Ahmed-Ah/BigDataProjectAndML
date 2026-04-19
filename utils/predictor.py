# ==============================================================================
# project/utils/predictor.py
# ==============================================================================
import numpy as np
import config


def predict_image(model, image_array):
    """
    Predicts disease from a preprocessed image array.

    Args:
        model: Trained Keras model.
        image_array: NumPy array of shape (224, 224, 3), preprocessed (rescaled 1./255).

    Returns:
        dict: Contains 'predicted_class' and 'confidence'.
    """
    # Add batch dimension
    img_batch = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(img_batch, verbose=0)
    predicted_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100

    # Get class name (Note: model needs access to class indices)
    # To make it truly reusable, we infer it from model output shape or pass it
    # Here we load it from the saved JSON structure if available, or assume standard mapping
    class_names = list(model.output_names)  # Fallback
    if hasattr(model, "class_indices"):
        class_names = list(model.class_indices.keys())
    else:
        # If not attached, return index as string (handled cleanly in evaluate.py where class map exists)
        class_names = [str(i) for i in range(config.NUM_CLASSES)]

    predicted_class = class_names[predicted_idx]

    return {"predicted_class": predicted_class, "confidence": float(confidence)}

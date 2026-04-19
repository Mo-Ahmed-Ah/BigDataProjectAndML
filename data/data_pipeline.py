# ==============================================================================
# project/data/data_pipeline.py
# ==============================================================================
import os
import json
import random
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config


def resolve_dataset_paths():
    """
    Dynamically searches the 'data/' directory for the 'Train' and 'Valid' folders.
    Case-insensitive search to handle Windows extraction variations.
    """
    print("[DATA] Scanning for dataset directories...")
    data_dir = config.DATA_DIR

    train_dir = None
    valid_dir = None

    # os.walk recursively goes through all folders inside data/
    for root, dirs, files in os.walk(data_dir):
        # Ignore hidden folders or system files like __MACOSX
        dirs[:] = [d for d in dirs if not d.startswith(".")]

        # Case-insensitive check for 'Train' and 'Valid'
        for d in dirs:
            if d.lower() == "train":
                potential_train = os.path.join(root, d)
                # Ensure it actually contains image class folders
                if os.listdir(potential_train):
                    train_dir = potential_train

            elif d.lower() == "valid":
                potential_valid = os.path.join(root, d)
                if os.listdir(potential_valid):
                    valid_dir = potential_valid

        # Stop searching if both are found
        if train_dir and valid_dir:
            break

    if train_dir and valid_dir:
        # Update global config so other modules can use them
        config.TRAIN_DIR = train_dir
        config.VALID_DIR = valid_dir
        print(f"[DATA] Found Train directory at: {train_dir}")
        print(f"[DATA] Found Valid directory at: {valid_dir}")
        return True
    else:
        print("[DATA] ERROR: Could not automatically find 'Train' and 'Valid' folders.")
        print(f"[DATA] Searching inside: {data_dir}")

        # DEBUG: Print what folders actually exist to help the user
        print(
            "\n[DEBUG] Here are the folders I actually found inside your 'data' directory:"
        )
        found_any = False
        for root, dirs, files in os.walk(data_dir):
            level = root.replace(data_dir, "").count(os.sep)
            indent = " " * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            subindent = " " * 2 * (level + 1)
            for file in dirs[:5]:  # Only print first 5 subfolders to avoid spam
                print(f"{subindent}{file}/")
            if len(dirs) > 5:
                print(f"{subindent}... and {len(dirs) - 5} more folders")
            found_any = True
            if level > 2:  # Don't go too deep in debug printing
                break

        if not found_any:
            print("The 'data' folder is completely EMPTY!")

        return False


def verify_directories():
    """Ensure that the required dataset directories exist."""
    # First, try to find the paths automatically
    found = resolve_dataset_paths()

    if not found:
        raise FileNotFoundError(
            f"Dataset directories not found inside {config.DATA_DIR}. "
            f"Read the DEBUG output above to see what is actually in your data folder."
        )

    # Double check they actually exist on disk
    if not os.path.exists(config.TRAIN_DIR) or not os.path.exists(config.VALID_DIR):
        raise FileNotFoundError(
            "Resolved paths are invalid. Please check your dataset structure."
        )

    print("[DATA] Dataset directories verified successfully.")


def create_test_split():
    """
    Extracts 20% of validation data to create an unseen test set.
    Prevents data leakage by strictly filtering filenames.
    """
    print("[DATA] Creating TEST set from Validation (20%)...")

    valid_files = []
    for class_name in os.listdir(config.VALID_DIR):
        class_dir = os.path.join(config.VALID_DIR, class_name)
        if os.path.isdir(class_dir):
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    # Relative path from VALID_DIR
                    rel_path = os.path.join(class_name, fname)
                    valid_files.append({"filepath": rel_path, "class": class_name})

    valid_df = pd.DataFrame(valid_files)

    test_dfs = []
    val_dfs = []

    for cls in valid_df["class"].unique():
        cls_df = valid_df[valid_df["class"] == cls]
        # Calculate 20% test size, ensuring at least 1 image per class in test
        test_size = max(1, int(len(cls_df) * config.TEST_SPLIT_RATIO))

        test_sample = cls_df.sample(n=test_size, random_state=config.RANDOM_STATE)
        val_sample = cls_df.drop(test_sample.index)

        test_dfs.append(test_sample)
        val_dfs.append(val_sample)

    test_df = pd.concat(test_dfs).reset_index(drop=True)
    filtered_val_df = pd.concat(val_dfs).reset_index(drop=True)

    # Save test filenames to JSON to ensure no leakage later
    test_filenames = test_df["filepath"].tolist()
    test_json_path = os.path.join(config.OUTPUT_DIR, "test_filenames.json")
    with open(test_json_path, "w") as f:
        json.dump(test_filenames, f, indent=4)

    print(f"[DATA] Test set created with {len(test_df)} images.")
    print(f"[DATA] Filtered Validation set has {len(filtered_val_df)} images.")
    print(f"[DATA] Test filenames saved to {test_json_path}")

    return filtered_val_df, test_df


def build_generators():
    """Builds train, validation, and test data generators with augmentation."""
    print("[DATA] Building Data Generators...")

    # Augmentation for Training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    # Only rescaling for Validation and Test
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    # Train Generator (flow from directory)
    train_generator = train_datagen.flow_from_directory(
        directory=config.TRAIN_DIR,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )

    # Get filtered splits
    filtered_val_df, test_df = create_test_split()

    # Ensure class indices match between train and val/test by mapping strings to train indices
    filtered_val_df["class_int"] = filtered_val_df["class"].map(
        train_generator.class_indices
    )
    test_df["class_int"] = test_df["class"].map(train_generator.class_indices)

    # Validation Generator (flow from dataframe - excludes test set)
    val_generator = val_test_datagen.flow_from_dataframe(
        dataframe=filtered_val_df,
        directory=config.VALID_DIR,
        x_col="filepath",
        y_col="class_int",
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode="raw",
        shuffle=False,
    )

    # Test Generator (flow from dataframe - strictly unseen data)
    test_generator = val_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        directory=config.VALID_DIR,
        x_col="filepath",
        y_col="class_int",
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode="raw",
        shuffle=False,
    )

    # Manually assign class_indices so evaluation scripts can map numbers back to names
    val_generator.class_indices = train_generator.class_indices
    test_generator.class_indices = train_generator.class_indices

    print(f"[DATA] Found {train_generator.samples} training images.")
    print(f"[DATA] Found {len(filtered_val_df)} validation images.")
    print(f"[DATA] Found {len(test_df)} testing images.")

    return train_generator, val_generator, test_generator

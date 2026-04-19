# ==============================================================================
# project/setup/setup_environment.py
# ==============================================================================
import subprocess
import importlib.util
import sys
import os
import zipfile

# Need to import config to access DATA_DIR
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def install_package(package):
    print(f"[SETUP] Installing {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def check_and_install_packages():
    required_packages = {
        "tensorflow": "tensorflow",
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "scikit-learn": "scikit-learn",
        "Pillow": "Pillow",
    }

    for package_name, pip_name in required_packages.items():
        if importlib.util.find_spec(package_name) is None:
            install_package(pip_name)
        else:
            print(f"[SETUP] {package_name} is already installed.")


def auto_extract_dataset():
    """Checks if the Kaggle ZIP exists in the data folder and extracts it automatically."""
    data_dir = config.DATA_DIR
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    for f in os.listdir(data_dir):
        if f.lower().endswith(".zip"):
            zip_path = os.path.join(data_dir, f)
            print(f"\n[SETUP] Found dataset ZIP file: {zip_path}")
            print(f"[SETUP] Extracting dataset... (This may take a few minutes)")
            try:
                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(data_dir)
                print(f"[SETUP] Dataset extracted successfully!")
                # Optionally delete the zip after extraction to save space (uncomment if desired)
                # os.remove(zip_path)
                return True
            except Exception as e:
                print(f"[SETUP] Error extracting ZIP file: {e}")
                return False
    return False


def verify_gpu():
    print("\n[SETUP] Verifying GPU availability...")
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f"[SETUP] SUCCESS: {len(gpus)} GPU(s) detected.")
            for gpu in gpus:
                print(f"         - {gpu.name}")
        else:
            print(
                "[SETUP] WARNING: No GPU detected. Training will run on CPU (slower)."
            )
    except Exception as e:
        print(f"[SETUP] Error checking GPU: {e}")


def print_versions():
    print("\n[SETUP] Environment Versions:")
    try:
        import tensorflow as tf

        print(f"         - TensorFlow: {tf.__version__}")
    except:
        pass
    try:
        import numpy as np

        print(f"         - NumPy: {np.__version__}")
    except:
        pass
    try:
        import pandas as pd

        print(f"         - Pandas: {pd.__version__}")
    except:
        pass


def run_setup():
    print("=" * 60)
    print("STARTING ENVIRONMENT SETUP")
    print("=" * 60)
    check_and_install_packages()
    auto_extract_dataset()  # <-- ADDED: Automatically extracts if ZIP is present
    verify_gpu()
    print_versions()
    print("=" * 60)
    print("ENVIRONMENT SETUP COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    run_setup()

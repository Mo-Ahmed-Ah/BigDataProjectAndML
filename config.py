# ==============================================================================
# project/config.py
# ==============================================================================
import os

# Base directory is the parent of the 'config.py' file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# These will be dynamically resolved by data_pipeline.py
TRAIN_DIR = None
VALID_DIR = None

# Model Parameters
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 38
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 3)

# Training Parameters
EPOCHS = 30
CHUNK_SIZE = 5
INITIAL_LEARNING_RATE = 1e-3

# Test Split
TEST_SPLIT_RATIO = 0.20
RANDOM_STATE = 42

# Ensure output directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

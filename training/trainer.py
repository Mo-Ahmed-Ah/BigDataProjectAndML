# ==============================================================================
# project/training/trainer.py
# ==============================================================================
import os
import json
import time
from training.callbacks import get_callbacks
import config

def load_state():
    """Loads the training state from JSON."""
    state_path = os.path.join(config.OUTPUT_DIR, "training_state.json")
    if os.path.exists(state_path):
        with open(state_path, 'r') as f:
            return json.load(f)
    return {"current_epoch": 0, "completed": False}

def save_state(state):
    """Saves the current training state to JSON."""
    state_path = os.path.join(config.OUTPUT_DIR, "training_state.json")
    with open(state_path, 'w') as f:
        json.dump(state, f, indent=4)

def load_history():
    """Loads accumulated training history."""
    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            return json.load(f)
    return {
        "loss": [], "accuracy": [], "top_3_accuracy": [],
        "val_loss": [], "val_accuracy": [], "val_top_3_accuracy": []
    }

def save_history(history):
    """Saves accumulated training history to JSON."""
    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)

def train_model(model, train_generator, val_generator):
    """
    Implements CHUNK TRAINING.
    Trains for CHUNK_SIZE epochs, pauses, saves state, and repeats.
    Supports network interruption recovery.
    """
    print("="*60)
    print("STARTING CHUNK TRAINING PROCESS")
    print("="*60)
    
    state = load_state()
    
    # Resume from best model if checkpoint exists
    best_model_path = os.path.join(config.OUTPUT_DIR, "best_model.h5")
    if state["current_epoch"] > 0 and os.path.exists(best_model_path):
        print(f"[TRAINER] Resuming from epoch {state['current_epoch']}. Loading best weights...")
        model.load_weights(best_model_path)
    elif state["current_epoch"] == 0:
        print("[TRAINER] Starting fresh training...")
        
    if state["completed"]:
        print("[TRAINER] Training is already marked as completed.")
        return model

    accumulated_history = load_history()
    callbacks = get_callbacks()

    while not state["completed"]:
        start_epoch = state["current_epoch"]
        end_epoch = start_epoch + config.CHUNK_SIZE
        
        # Cap at maximum epochs
        if end_epoch > config.EPOCHS:
            end_epoch = config.EPOCHS

        print(f"\n[TRAINER] --- Training Chunk: Epochs {start_epoch} to {end_epoch-1} ---")
        
        try:
            # Train for the chunk
            chunk_history = model.fit(
                train_generator,
                initial_epoch=start_epoch,
                epochs=end_epoch,
                validation_data=val_generator,
                callbacks=callbacks,
                verbose=1
            )
            
            # Accumulate history
            for key in accumulated_history.keys():
                if key in chunk_history.history:
                    accumulated_history[key].extend(chunk_history.history[key])
            save_history(accumulated_history)
            
            # Update state
            state["current_epoch"] = end_epoch
            if end_epoch >= config.EPOCHS:
                state["completed"] = True
            save_state(state)
            
            # Auto-Pause
            if not state["completed"]:
                print("\n[TRAINER] ✅ CHUNK COMPLETED. AUTO-PAUSING FOR 3 SECONDS...")
                time.sleep(3)
            else:
                print("\n[TRAINER] ✅ MAXIMUM EPOCHS REACHED. TRAINING FINISHED.")
                
        except Exception as e:
            print(f"\n[TRAINER] ❌ TRAINING INTERRUPTED at epoch {state['current_epoch']}: {e}")
            print("[TRAINER] Progress saved. Re-run main.py to resume from this checkpoint.")
            break

    # Save final model explicitly at the end of successful training
    if state["completed"]:
        final_model_path = os.path.join(config.OUTPUT_DIR, "final_model.h5")
        model.save(final_model_path)
        print(f"[TRAINER] Final model saved to {final_model_path}")

    return model
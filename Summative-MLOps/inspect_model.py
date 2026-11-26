
import tensorflow as tf
import json

from pathlib import Path

MODEL_PATH = Path("models/urbansound8k_cnn.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")

print("=" * 55)
print("URBANSOUND8K MODEL INSPECTION")
print("=" * 55)

# 1. Check model file
print("\n1. MODEL FILE")
print("Exists:", MODEL_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

print("File size (MB):", round(MODEL_PATH.stat().st_size / (1024 * 1024), 2))

# 2. Load actual trained model
print("\n2. LOADING MODEL")
model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")

# 3. Inspect architecture
print("\n3. MODEL ARCHITECTURE")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Total parameters:", model.count_params())

# 4. Inspect class names
print("\n4. CLASS MAPPING")

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

for index, name in class_mapping.items():
    print(f"{index}: {name}")

# 5. Verify output classes
print("\n5. OUTPUT VALIDATION")

assert model.output_shape[-1] == 10, (
    "Model does not produce 10 class outputs."
)

assert model.input_shape[1:] == (128, 173, 2), (
    "Unexpected model input dimensions."
)

assert len(class_mapping) == 10, (
    "Expected exactly 10 classes."
)

print("All model structure checks passed.")

print("\n" + "=" * 55)

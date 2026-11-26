
from pathlib import Path

from src.prediction.predictor import PredictionService

# Initialize the prediction service
predictor = PredictionService()

# Test recordings: one example from each class
sample_directory = Path("data/samples/demo_samples")

print("=" * 60)
print("URBANSOUND8K REAL AUDIO PREDICTION TEST")
print("=" * 60)

for class_directory in sorted(sample_directory.iterdir()):

    if not class_directory.is_dir():
        continue

    audio_files = list(class_directory.glob("*.wav"))

    if not audio_files:
        print(f"\nNo WAV recording found in {class_directory}")
        continue

    audio_file = audio_files[0]

    print(f"\nActual folder: {class_directory.name}")
    print(f"Audio file: {audio_file.name}")

    try:
        result = predictor.predict(audio_file)

        print(f"Predicted class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(
            f"Processing time: "
            f"{result['processing_time_ms']:.2f} ms"
        )

        print("Top 3 predictions:")

        for prediction in result["class_probabilities"][:3]:
            print(
                f"  {prediction['class_name']}: "
                f"{prediction['probability']:.4f}"
            )

    except Exception as error:
        print(f"Prediction failed: {error}")

print("\n" + "=" * 60)
print("PREDICTION TEST COMPLETED")
print("=" * 60)

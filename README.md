# Animal Classification Pipeline

A complete image analysis pipeline for identifying animal types in images.

## Features

- **Animal Classification**: Identifies dogs, cats, cows, sheep, horses, and more
- **Preprocessing**: Automatic image preprocessing (resize, normalize)
- **Transfer Learning**: Uses MobileNetV2 for efficient training
- **Data Augmentation**: Improves model robustness
- **Easy to Use**: Single file, simple API

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Structure

Organize your dataset as follows:

```
dataset/
    dog/
        img1.jpg
        img2.jpg
        ...
    cat/
        img1.jpg
        img2.jpg
        ...
    cow/
        ...
    sheep/
        ...
    horse/
        ...
```

## Usage

### 1. Train the Model

```python
from animal_classifier_pipeline import AnimalClassifierPipeline

# Initialize pipeline
pipeline = AnimalClassifierPipeline(
    image_size=(224, 224),
    animal_classes=['dog', 'cat', 'cow', 'sheep', 'horse']
)

# Load dataset
X_train, X_val, X_test, y_train, y_val, y_test = pipeline.load_dataset("path/to/dataset")

# Build and train model
pipeline.build_model(use_transfer_learning=True)
pipeline.train(X_train, y_train, X_val, y_val, epochs=20, batch_size=32)

# Evaluate
results = pipeline.evaluate(X_test, y_test)
print(f"Test Accuracy: {results['test_accuracy']:.4f}")

# Save model
pipeline.save_model("animal_classifier_model.h5")
```

### 2. Predict on New Images

```python
# Load saved model
pipeline.load_model("animal_classifier_model.h5")

# Predict single image
predicted_class, confidence = pipeline.predict("path/to/image.jpg")
print(f"Predicted: {predicted_class} (confidence: {confidence:.2%})")

# Predict batch of images
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]
results = pipeline.predict_batch(image_paths)
for img_path, (pred_class, conf) in zip(image_paths, results):
    print(f"{img_path}: {pred_class} ({conf:.2%})")
```

## Customization

- **Add more animal classes**: Update `animal_classes` parameter
- **Change image size**: Modify `image_size` parameter
- **Use custom CNN**: Set `use_transfer_learning=False` in `build_model()`
- **Adjust training**: Modify epochs, batch_size, or augmentation settings

## Model Architecture

- **Base**: MobileNetV2 (pre-trained on ImageNet)
- **Head**: Global Average Pooling + Dense layers
- **Output**: Softmax layer with number of classes

## Notes

- The pipeline automatically handles image preprocessing
- Supports JPG, PNG, JPEG formats
- Model uses transfer learning for better performance with small datasets
- Data augmentation is enabled by default to improve generalization



"""
Animal Classification Pipeline
A complete pipeline for identifying animal types in images.
Supports: dog, cat, cow, sheep, and other animals.
"""

import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from collections import Counter
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt


class AnimalClassifierPipeline:
    """
    Complete pipeline for animal image classification.
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int] = (224, 224),
        num_classes: int = 5,
        animal_classes: Optional[List[str]] = None
    ):
        """
        Initialize the pipeline.
        
        Args:
            image_size: Target image dimensions (height, width)
            num_classes: Number of animal classes
            animal_classes: List of animal class names (e.g., ['dog', 'cat', 'cow', 'sheep', 'horse'])
        """
        self.image_size = image_size
        self.num_classes = num_classes
        self.animal_classes = animal_classes or ['dog', 'cat', 'cow', 'sheep', 'horse']
        self.model = None
        self.base_model = None  # Store base model for fine-tuning
        self.label_encoder = LabelEncoder()
        self.history = None
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess a single image for model input.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image array
        """
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        img = cv2.resize(img, self.image_size)
        
        # Normalize pixel values to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        return img
    
    def preprocess_batch(self, image_paths: List[str]) -> np.ndarray:
        """
        Preprocess a batch of images.
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            Array of preprocessed images
        """
        images = []
        for path in image_paths:
            try:
                img = self.preprocess_image(path)
                images.append(img)
            except Exception as e:
                print(f"Error processing {path}: {e}")
                continue
        return np.array(images)
    
    def load_dataset(
        self,
        dataset_path: str,
        test_size: float = 0.2,
        validation_size: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load dataset from directory structure:
        dataset_path/
            dog/
                img1.jpg
                img2.jpg
            cat/
                img1.jpg
            ...
        
        Args:
            dataset_path: Root directory of the dataset
            test_size: Fraction of data for testing
            validation_size: Fraction of training data for validation
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        images = []
        labels = []
        
        dataset_path = Path(dataset_path)
        
        # Load images and labels
        for animal_class in self.animal_classes:
            class_dir = dataset_path / animal_class
            if not class_dir.exists():
                print(f"Warning: Directory {class_dir} does not exist. Skipping.")
                continue
            
            image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')) + \
                         list(class_dir.glob('*.jpeg'))
            
            for img_path in image_files:
                try:
                    img = self.preprocess_image(str(img_path))
                    images.append(img)
                    labels.append(animal_class)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    continue
        
        if len(images) == 0:
            raise ValueError("No images found in dataset!")
        
        X = np.array(images)
        y = self.label_encoder.fit_transform(labels)
        
        # Check if we have enough samples per class for stratified splitting
        class_counts = Counter(y)
        min_samples_per_class = min(class_counts.values())
        
        # Use stratified split only if we have at least 2 samples per class
        use_stratify = min_samples_per_class >= 2
        
        if not use_stratify:
            print(f"Warning: Some classes have only 1 sample. Using non-stratified splitting.")
            print(f"Class distribution: {dict(class_counts)}")
            print("Consider adding more images per class for better model performance.")
        
        # Split into train/val/test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=(test_size + validation_size), 
            random_state=42, 
            stratify=y if use_stratify else None
        )
        
        val_ratio = validation_size / (test_size + validation_size)
        # Check if we have enough samples for second split
        temp_class_counts = Counter(y_temp)
        min_temp_samples = min(temp_class_counts.values()) if temp_class_counts else 0
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, 
            test_size=(1 - val_ratio), 
            random_state=42, 
            stratify=y_temp if min_temp_samples >= 2 else None
        )
        
        print(f"Dataset loaded:")
        print(f"  Training: {len(X_train)} images")
        print(f"  Validation: {len(X_val)} images")
        print(f"  Test: {len(X_test)} images")
        print(f"  Classes: {self.label_encoder.classes_}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_model(self, use_transfer_learning: bool = True) -> keras.Model:
        """
        Build the classification model.
        
        Args:
            use_transfer_learning: If True, use MobileNetV2 as base, else use custom CNN
            
        Returns:
            Compiled Keras model
        """
        if use_transfer_learning:
            # Use MobileNetV2 as base (pre-trained on ImageNet)
            self.base_model = keras.applications.MobileNetV2(
                input_shape=(*self.image_size, 3),
                include_top=False,
                weights='imagenet'
            )
            self.base_model.trainable = False  # Freeze base model initially
            
            # Add custom classification head
            inputs = keras.Input(shape=(*self.image_size, 3))
            x = self.base_model(inputs, training=False)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(128, activation='relu')(x)
            x = layers.Dropout(0.2)(x)
            outputs = layers.Dense(len(self.animal_classes), activation='softmax')(x)
            
            model = keras.Model(inputs, outputs)
        else:
            # Custom CNN architecture
            model = models.Sequential([
                layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.image_size, 3)),
                layers.MaxPooling2D(2, 2),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.MaxPooling2D(2, 2),
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.MaxPooling2D(2, 2),
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.MaxPooling2D(2, 2),
                layers.Flatten(),
                layers.Dropout(0.5),
                layers.Dense(512, activation='relu'),
                layers.Dense(len(self.animal_classes), activation='softmax')
            ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 10,
        batch_size: int = 16,
        use_augmentation: bool = True,
        use_callbacks: bool = True,
        checkpoint_path: str = "best_model.h5",
        patience: int = 5
    ):
        """
        Train the model.
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            use_augmentation: Whether to use data augmentation
            use_callbacks: Whether to use EarlyStopping and ModelCheckpoint
            checkpoint_path: Path to save best model
            patience: EarlyStopping patience (epochs to wait before stopping)
        """
        if self.model is None:
            self.build_model()
        
        # Setup callbacks
        callbacks = []
        if use_callbacks:
            # EarlyStopping - останавливает обучение если нет улучшения
            early_stopping = keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            )
            
            # ModelCheckpoint - сохраняет лучшую модель
            model_checkpoint = keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
            
            callbacks = [early_stopping, model_checkpoint]
        
        # Data augmentation
        if use_augmentation:
            datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                zoom_range=0.2,
                fill_mode='nearest'
            )
            train_generator = datagen.flow(X_train, y_train, batch_size=batch_size)
        else:
            train_generator = (X_train, y_train)
        
        # Training
        if use_augmentation:
            self.history = self.model.fit(
                train_generator,
                steps_per_epoch=len(X_train) // batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        else:
            self.history = self.model.fit(
                X_train, y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        
        # Load best model if callbacks were used
        if use_callbacks and os.path.exists(checkpoint_path):
            print(f"\nLoading best model from {checkpoint_path}")
            self.model.load_weights(checkpoint_path)
    
    def unfreeze_top_layers(self, num_layers: int = 20):
        """
        Разморозить верхние N слоёв базовой модели для fine-tuning.
        
        Args:
            num_layers: Количество верхних слоёв для разморозки
        """
        if self.base_model is None:
            raise ValueError("Base model not found! Use build_model with use_transfer_learning=True first.")
        
        # Разморозить верхние слои
        self.base_model.trainable = True
        
        # Заморозить все слои кроме верхних N
        total_layers = len(self.base_model.layers)
        layers_to_unfreeze = min(num_layers, total_layers)
        
        for layer in self.base_model.layers[:-layers_to_unfreeze]:
            layer.trainable = False
        
        # Перекомпилировать модель с меньшим learning rate
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),  # Маленький LR для fine-tuning
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"Unfrozen top {layers_to_unfreeze} layers out of {total_layers} total layers")
        print(f"Trainable layers: {sum(1 for layer in self.base_model.layers if layer.trainable)}")
    
    def fine_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        frozen_epochs: int = 10,
        fine_tune_epochs: int = 10,
        batch_size: int = 16,
        num_layers_to_unfreeze: int = 20,
        fine_tune_lr: float = 1e-5,
        use_augmentation: bool = True,
        checkpoint_path: str = "best_model.h5",
        patience: int = 5
    ):
        """
        Двухэтапное обучение с fine-tuning:
        1. Обучить голову с замороженным base_model
        2. Разморозить верхние слои и дообучить с маленьким LR
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            frozen_epochs: Эпохи для обучения головы (frozen base)
            fine_tune_epochs: Эпохи для fine-tuning (unfrozen layers)
            batch_size: Batch size
            num_layers_to_unfreeze: Количество верхних слоёв для разморозки
            fine_tune_lr: Learning rate для fine-tuning (1e-5 до 1e-4)
            use_augmentation: Использовать data augmentation
            checkpoint_path: Путь для сохранения лучшей модели
            patience: Patience для EarlyStopping
        """
        if self.model is None:
            self.build_model(use_transfer_learning=True)
        
        print("=" * 60)
        print("STAGE 1: Training head with frozen base model")
        print("=" * 60)
        
        # Этап 1: Обучение головы с замороженным base_model
        self.train(
            X_train, y_train, X_val, y_val,
            epochs=frozen_epochs,
            batch_size=batch_size,
            use_augmentation=use_augmentation,
            use_callbacks=True,
            checkpoint_path=checkpoint_path.replace('.h5', '_stage1.h5'),
            patience=patience
        )
        
        print("\n" + "=" * 60)
        print("STAGE 2: Fine-tuning with unfrozen top layers")
        print("=" * 60)
        
        # Этап 2: Разморозка и дообучение
        self.unfreeze_top_layers(num_layers_to_unfreeze)
        
        # Обновить learning rate
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks для fine-tuning
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Data augmentation
        if use_augmentation:
            datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                zoom_range=0.2,
                fill_mode='nearest'
            )
            train_generator = datagen.flow(X_train, y_train, batch_size=batch_size)
            
            # Обучение fine-tuning
            fine_tune_history = self.model.fit(
                train_generator,
                steps_per_epoch=len(X_train) // batch_size,
                epochs=fine_tune_epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        else:
            fine_tune_history = self.model.fit(
                X_train, y_train,
                batch_size=batch_size,
                epochs=fine_tune_epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        
        # Объединить историю обучения
        if self.history is not None:
            # Объединить метрики из обоих этапов
            combined_history = {}
            for key in self.history.history.keys():
                combined_history[key] = (
                    self.history.history[key] + fine_tune_history.history[key]
                )
            self.history.history = combined_history
        
        # Загрузить лучшую модель
        if os.path.exists(checkpoint_path):
            print(f"\nLoading best fine-tuned model from {checkpoint_path}")
            self.model.load_weights(checkpoint_path)
        
        print("\n" + "=" * 60)
        print("Fine-tuning completed!")
        print("=" * 60)
    
    def predict(self, image_path: str) -> Tuple[str, float]:
        """
        Predict animal class for a single image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.model is None:
            raise ValueError("Model not trained! Please train the model first.")
        
        # Preprocess image
        img = self.preprocess_image(image_path)
        img_batch = np.expand_dims(img, axis=0)
        
        # Predict
        predictions = self.model.predict(img_batch, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_idx])
        
        predicted_class = self.label_encoder.inverse_transform([predicted_idx])[0]
        
        return predicted_class, confidence
    
    def predict_batch(self, image_paths: List[str]) -> List[Tuple[str, float]]:
        """
        Predict animal classes for multiple images.
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of (predicted_class, confidence) tuples
        """
        if self.model is None:
            raise ValueError("Model not trained! Please train the model first.")
        
        # Preprocess batch
        images = self.preprocess_batch(image_paths)
        
        # Predict
        predictions = self.model.predict(images, verbose=0)
        results = []
        
        for pred in predictions:
            predicted_idx = np.argmax(pred)
            confidence = float(pred[predicted_idx])
            predicted_class = self.label_encoder.inverse_transform([predicted_idx])[0]
            results.append((predicted_class, confidence))
        
        return results
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test images
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained! Please train the model first.")
        
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy
        }
    
    def visualize_predictions(
        self,
        image_paths: List[str],
        figsize: Tuple[int, int] = (15, 10)
    ):
        """
        Visualize images with their predicted labels and confidence scores.
        
        Args:
            image_paths: List of image file paths to predict and visualize
            figsize: Figure size (width, height)
        """
        if self.model is None:
            raise ValueError("Model not trained! Please load or train the model first.")
        
        # Get predictions
        results = self.predict_batch(image_paths)
        
        # Load and prepare images
        images = []
        labels = []
        confidences = []
        filenames = []
        
        for img_path, (pred_class, confidence) in zip(image_paths, results):
            try:
                # Read original image (not preprocessed)
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Warning: Could not read {img_path}")
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                images.append(img)
                labels.append(pred_class)
                confidences.append(confidence)
                filenames.append(Path(img_path).name)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
        
        if len(images) == 0:
            print("No images found to visualize!")
            return
        
        # Calculate grid dimensions
        num_images = len(images)
        cols = min(4, num_images)
        rows = (num_images + cols - 1) // cols
        
        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        
        # Handle different subplot configurations
        if num_images == 1:
            axes_flat = [axes]
        elif rows == 1:
            axes_flat = axes if isinstance(axes, np.ndarray) else [axes]
        elif cols == 1:
            axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]
        else:
            axes_flat = axes.flatten()
        
        # Display images with predictions
        for idx, (img, label, confidence, filename) in enumerate(zip(images, labels, confidences, filenames)):
            ax = axes_flat[idx]
            ax.imshow(img)
            
            # Create title with prediction and confidence
            title = f"{label}\n{confidence:.2%} confidence\n{filename}"
            ax.set_title(title, fontsize=10, fontweight='bold', 
                        color='green' if confidence > 0.8 else 'orange' if confidence > 0.5 else 'red')
            ax.axis('off')
        
        # Hide unused subplots
        if len(axes_flat) > num_images:
            for idx in range(num_images, len(axes_flat)):
                axes_flat[idx].axis('off')
        
        plt.suptitle(f"Model Predictions ({num_images} images)", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # Print summary
        print("\nPrediction Summary:")
        for img_path, (pred_class, conf) in zip(image_paths, results):
            print(f"  {Path(img_path).name}: {pred_class} ({conf:.2%})")
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save!")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a saved model."""
        self.model = keras.models.load_model(filepath)
        # Fit label encoder with animal classes (needed for prediction)
        self.label_encoder.fit(self.animal_classes)
        print(f"Model loaded from {filepath}")
    
    def visualize_dataset(
        self,
        dataset_path: str,
        images_per_class: int = 5,
        figsize: Tuple[int, int] = (15, 10)
    ):
        """
        Visualize images from the dataset with their labels.
        
        Args:
            dataset_path: Root directory of the dataset
            images_per_class: Number of images to show per class
            figsize: Figure size (width, height)
        """
        dataset_path = Path(dataset_path)
        
        # Collect images and labels
        all_images = []
        all_labels = []
        all_paths = []
        
        for animal_class in self.animal_classes:
            class_dir = dataset_path / animal_class
            if not class_dir.exists():
                continue
            
            image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')) + \
                         list(class_dir.glob('*.jpeg'))
            
            # Take up to images_per_class images
            for img_path in image_files[:images_per_class]:
                try:
                    # Read original image (not preprocessed)
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    all_images.append(img)
                    all_labels.append(animal_class)
                    all_paths.append(img_path.name)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    continue
        
        if len(all_images) == 0:
            print("No images found to visualize!")
            return
        
        # Calculate grid dimensions
        num_images = len(all_images)
        cols = min(5, max(len(self.animal_classes), 3))
        rows = (num_images + cols - 1) // cols
        
        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Flatten axes for easier indexing
        axes_flat = axes.flatten()
        
        # Display images
        for idx, (img, label, path) in enumerate(zip(all_images, all_labels, all_paths)):
            ax = axes_flat[idx]
            ax.imshow(img)
            ax.set_title(f"{label}\n{path}", fontsize=10, fontweight='bold')
            ax.axis('off')
        
        # Hide unused subplots
        for idx in range(num_images, len(axes_flat)):
            axes_flat[idx].axis('off')
        
        plt.suptitle(f"Dataset Visualization ({num_images} images)", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # Print summary
        from collections import Counter
        label_counts = Counter(all_labels)
        print("\nDataset Summary:")
        for label, count in label_counts.items():
            print(f"  {label}: {count} image(s)")
    
    def plot_training_history(self):
        """Plot training history (accuracy and loss)."""
        if self.history is None:
            print("No training history available.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.legend()
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('Model Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        figsize: Tuple[int, int] = (10, 8)
    ):
        """
        Plot confusion matrix heatmap for test set.
        
        Args:
            X_test: Test images
            y_test: True labels
            figsize: Figure size
        """
        if self.model is None:
            raise ValueError("Model not trained! Please train the model first.")
        
        # Get predictions
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Create confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        # Plot heatmap
        plt.figure(figsize=figsize)
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.show()
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))
    
    def plot_prediction_probabilities(
        self,
        image_path: str,
        figsize: Tuple[int, int] = (12, 6)
    ):
        """
        Plot prediction probabilities for all classes for a single image.
        
        Args:
            image_path: Path to image file
            figsize: Figure size
        """
        if self.model is None:
            raise ValueError("Model not trained! Please load or train the model first.")
        
        # Preprocess and predict
        img = self.preprocess_image(image_path)
        img_batch = np.expand_dims(img, axis=0)
        predictions = self.model.predict(img_batch, verbose=0)[0]
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        # Sort by probability
        sorted_indices = np.argsort(predictions)[::-1]
        sorted_probs = predictions[sorted_indices]
        sorted_classes = class_names[sorted_indices]
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Left: Original image
        original_img = cv2.imread(image_path)
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        ax1.imshow(original_img)
        ax1.set_title(f"Image: {Path(image_path).name}", fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Right: Probability bar chart
        colors = ['green' if i == 0 else 'lightblue' for i in range(len(sorted_classes))]
        bars = ax2.barh(range(len(sorted_classes)), sorted_probs, color=colors)
        ax2.set_yticks(range(len(sorted_classes)))
        ax2.set_yticklabels(sorted_classes)
        ax2.set_xlabel('Probability', fontsize=12)
        ax2.set_title('Prediction Probabilities', fontsize=12, fontweight='bold')
        ax2.set_xlim([0, 1])
        
        # Add value labels on bars
        for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
            ax2.text(prob + 0.01, i, f'{prob:.2%}', 
                    va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Print top predictions
        print(f"\nTop Predictions for {Path(image_path).name}:")
        for i, (cls, prob) in enumerate(zip(sorted_classes[:3], sorted_probs[:3]), 1):
            print(f"  {i}. {cls}: {prob:.2%}")
    
    def visualize_with_heatmap(
        self,
        image_paths: List[str],
        figsize: Tuple[int, int] = (18, 12)
    ):
        """
        Visualize images with detailed grid showing predictions, probabilities, and heatmaps.
        
        Args:
            image_paths: List of image file paths
            figsize: Figure size
        """
        if self.model is None:
            raise ValueError("Model not trained! Please load or train the model first.")
        
        # Get predictions
        results = self.predict_batch(image_paths)
        
        # Load images and get all predictions
        images = []
        labels = []
        confidences = []
        filenames = []
        all_probs = []
        
        for img_path in image_paths:
            try:
                # Read original image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Get prediction probabilities
                preprocessed = self.preprocess_image(img_path)
                img_batch = np.expand_dims(preprocessed, axis=0)
                probs = self.model.predict(img_batch, verbose=0)[0]
                
                pred_class, confidence = results[image_paths.index(img_path)]
                
                images.append(img_rgb)
                labels.append(pred_class)
                confidences.append(confidence)
                filenames.append(Path(img_path).name)
                all_probs.append(probs)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        if len(images) == 0:
            print("No images found to visualize!")
            return
        
        # Create figure with subplots (2 columns: image + probability chart)
        num_images = len(images)
        fig, axes = plt.subplots(num_images, 2, figsize=figsize)
        
        if num_images == 1:
            axes = axes.reshape(1, -1)
        
        class_names = self.label_encoder.classes_
        
        for idx, (img, label, confidence, filename, probs) in enumerate(
            zip(images, labels, confidences, filenames, all_probs)
        ):
            # Left: Image with prediction
            ax_img = axes[idx, 0]
            ax_img.imshow(img)
            title = f"{label} ({confidence:.2%})\n{filename}"
            ax_img.set_title(title, fontsize=11, fontweight='bold',
                           color='green' if confidence > 0.8 else 'orange' if confidence > 0.5 else 'red')
            ax_img.axis('off')
            
            # Right: Probability bar chart
            ax_prob = axes[idx, 1]
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            sorted_classes = class_names[sorted_indices]
            
            colors = ['green' if i == 0 else 'lightblue' for i in range(len(sorted_classes))]
            bars = ax_prob.barh(range(len(sorted_classes)), sorted_probs, color=colors)
            ax_prob.set_yticks(range(len(sorted_classes)))
            ax_prob.set_yticklabels(sorted_classes, fontsize=9)
            ax_prob.set_xlabel('Probability', fontsize=10)
            ax_prob.set_title('All Class Probabilities', fontsize=10, fontweight='bold')
            ax_prob.set_xlim([0, 1])
            
            # Add value labels
            for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
                if prob > 0.01:  # Only show if > 1%
                    ax_prob.text(prob + 0.01, i, f'{prob:.1%}', 
                               va='center', fontsize=8)
        
        plt.suptitle(f"Detailed Classification Analysis ({num_images} images)", 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def plot_class_distribution(
        self,
        dataset_path: str,
        figsize: Tuple[int, int] = (10, 6)
    ):
        """
        Plot distribution of classes in the dataset.
        
        Args:
            dataset_path: Root directory of the dataset
            figsize: Figure size
        """
        dataset_path = Path(dataset_path)
        
        class_counts = {}
        for animal_class in self.animal_classes:
            class_dir = dataset_path / animal_class
            if class_dir.exists():
                image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')) + \
                             list(class_dir.glob('*.jpeg'))
                class_counts[animal_class] = len(image_files)
        
        if len(class_counts) == 0:
            print("No images found in dataset!")
            return
        
        # Create bar chart
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        
        plt.figure(figsize=figsize)
        bars = plt.bar(classes, counts, color='steelblue', edgecolor='black', alpha=0.7)
        plt.xlabel('Animal Class', fontsize=12, fontweight='bold')
        plt.ylabel('Number of Images', fontsize=12, fontweight='bold')
        plt.title('Dataset Class Distribution', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.grid(axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.show()
        
        print("\nClass Distribution:")
        for cls, count in class_counts.items():
            print(f"  {cls}: {count} image(s)")


# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = AnimalClassifierPipeline(
        image_size=(224, 224),
        animal_classes=['dog', 'cat', 'cow', 'sheep', 'horse']
    )
    
    dataset_path = "/home/muhalek/pipeline/dataset" 
    
    # Visualize dataset (optional - see images with their labels)
    # pipeline.visualize_dataset(dataset_path, images_per_class=5)
    
    # Load dataset
    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.load_dataset(dataset_path)
    
    # Build model
    pipeline.build_model(use_transfer_learning=True)
    
    # Вариант 1: Простое обучение с callbacks
    # pipeline.train(
    #     X_train, y_train, X_val, y_val, 
    #     epochs=20, 
    #     batch_size=32,
    #     use_callbacks=True,  # EarlyStopping + ModelCheckpoint
    #     checkpoint_path="best_model.h5",
    #     patience=5
    # )
    
    # Вариант 2: Fine-tuning (рекомендуется для малого датасета)
    pipeline.fine_tune(
        X_train, y_train, X_val, y_val,
        frozen_epochs=10,        # Обучить голову 5-10 эпох (frozen)
        fine_tune_epochs=10,     # Дообучить с размороженными слоями
        batch_size=16,
        num_layers_to_unfreeze=20,  # Разморозить верхние N слоёв
        fine_tune_lr=1e-5,       # Маленький LR для fine-tuning (1e-5 до 1e-4)
        use_augmentation=True,
        checkpoint_path="best_model.h5",
        patience=5
    )
    
    # Evaluate
    results = pipeline.evaluate(X_test, y_test)
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    
    # Save final model
    pipeline.save_model("animal_classifier_model.h5")
    
    # Plot training history
    pipeline.plot_training_history()

    # Example 2: Load saved model and predict
    # Uncomment when you have a trained model:
    pipeline.load_model("animal_classifier_model.h5")
    
    # Predict single image (use actual image file path, not directory)
    image_path = "/home/muhalek/pipeline/dataset/cow/img1.jpeg"  # Update to your test image
    predicted_class, confidence = pipeline.predict(image_path)
    print(f"Predicted: {predicted_class} (confidence: {confidence:.2%})")
    
    # Predict batch and visualize (use actual image file paths)
    image_paths = [
        "/home/muhalek/pipeline/dataset/cow/img1.jpeg",
        "/home/muhalek/pipeline/dataset/horse/img1.jpeg",
        "/home/muhalek/pipeline/dataset/cow/img2.jpeg"
    ]
    
    # Visualize predictions with images
    pipeline.visualize_predictions(image_paths)
    
    # Detailed visualizations:
    
    # 1. Confusion Matrix Heatmap (after training)
    pipeline.plot_confusion_matrix(X_test, y_test)
    
    # 2. Prediction Probabilities for single image
    pipeline.plot_prediction_probabilities(image_path)
    
    # 3. Detailed grid with images and probability charts
    pipeline.visualize_with_heatmap(image_paths)
    
    # 4. Dataset class distribution
    pipeline.plot_class_distribution(dataset_path)

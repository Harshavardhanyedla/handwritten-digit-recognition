"""
Handwritten Digit Recognition using MNIST Dataset and CNN
========================================================

This project implements a Convolutional Neural Network (CNN) for recognizing
handwritten digits using the MNIST dataset. The project covers:

1. Python Fundamentals (Data Structures, Loops, Error Handling, Classes)
2. Data Science and Machine Learning Foundations
3. Machine Learning Algorithms
4. Deep Learning with CNN
5. Artificial Intelligence Applications

Author: AI Assistant
Date: 2024
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class MNISTDataLoader:
    """
    A class to handle MNIST dataset loading and preprocessing.
    Demonstrates Python classes and object-oriented programming.
    """
    
    def __init__(self):
        """Initialize the data loader."""
        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None
        self.class_names = [str(i) for i in range(10)]
    
    def load_data(self):
        """
        Load MNIST dataset from Keras.
        Demonstrates error handling and data loading.
        """
        try:
            print("Loading MNIST dataset...")
            (self.x_train, self.y_train), (self.x_test, self.y_test) = keras.datasets.mnist.load_data()
            print(f"Training data shape: {self.x_train.shape}")
            print(f"Training labels shape: {self.y_train.shape}")
            print(f"Test data shape: {self.x_test.shape}")
            print(f"Test labels shape: {self.y_test.shape}")
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        """
        Preprocess the data for CNN input.
        Demonstrates data normalization and reshaping.
        """
        try:
            # Normalize pixel values to [0, 1]
            self.x_train = self.x_train.astype('float32') / 255.0
            self.x_test = self.x_test.astype('float32') / 255.0
            
            # Reshape data for CNN (add channel dimension)
            self.x_train = self.x_train.reshape(-1, 28, 28, 1)
            self.x_test = self.x_test.reshape(-1, 28, 28, 1)
            
            # Convert labels to categorical (one-hot encoding)
            self.y_train = keras.utils.to_categorical(self.y_train, 10)
            self.y_test = keras.utils.to_categorical(self.y_test, 10)
            
            print("Data preprocessing completed successfully!")
            print(f"Preprocessed training data shape: {self.x_train.shape}")
            print(f"Preprocessed test data shape: {self.x_test.shape}")
            return True
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return False
    
    def visualize_samples(self, num_samples=9):
        """
        Visualize sample images from the dataset.
        Demonstrates data visualization and loops.
        """
        plt.figure(figsize=(10, 10))
        for i in range(num_samples):
            plt.subplot(3, 3, i + 1)
            # Convert back to original format for visualization
            img = self.x_train[i].reshape(28, 28)
            plt.imshow(img, cmap='gray')
            plt.title(f'Label: {np.argmax(self.y_train[i])}')
            plt.axis('off')
        plt.tight_layout()
        plt.savefig('mnist_samples.png', dpi=300, bbox_inches='tight')
        plt.show()

class CNNDigitRecognizer:
    """
    CNN model for handwritten digit recognition.
    Demonstrates deep learning concepts and model architecture.
    """
    
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        """
        Initialize the CNN model.
        
        Args:
            input_shape: Shape of input images
            num_classes: Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build_model(self):
        """
        Build the CNN architecture.
        Demonstrates deep learning model construction.
        """
        try:
            self.model = keras.Sequential([
                # First Convolutional Block
                layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Second Convolutional Block
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Third Convolutional Block
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.25),
                
                # Flatten and Dense Layers
                layers.Flatten(),
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, activation='softmax')
            ])
            
            # Compile the model
            self.model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            print("CNN model built successfully!")
            self.model.summary()
            return True
        except Exception as e:
            print(f"Error building model: {e}")
            return False
    
    def train_model(self, x_train, y_train, x_val, y_val, epochs=10, batch_size=128):
        """
        Train the CNN model.
        Demonstrates model training and validation.
        
        Args:
            x_train, y_train: Training data and labels
            x_val, y_val: Validation data and labels
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        try:
            # Define callbacks
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',
                    patience=3,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=2,
                    min_lr=0.0001
                )
            ]
            
            print("Starting model training...")
            self.history = self.model.fit(
                x_train, y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(x_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
            
            print("Model training completed!")
            return True
        except Exception as e:
            print(f"Error during training: {e}")
            return False
    
    def evaluate_model(self, x_test, y_test):
        """
        Evaluate the trained model.
        Demonstrates model evaluation and metrics.
        """
        try:
            # Get predictions
            y_pred = self.model.predict(x_test)
            y_pred_classes = np.argmax(y_pred, axis=1)
            y_true_classes = np.argmax(y_test, axis=1)
            
            # Calculate test accuracy
            test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
            
            print(f"\nTest Accuracy: {test_accuracy:.4f}")
            print(f"Test Loss: {test_loss:.4f}")
            
            # Classification report
            print("\nClassification Report:")
            print(classification_report(y_true_classes, y_pred_classes, 
                                      target_names=[str(i) for i in range(10)]))
            
            return test_accuracy, y_pred_classes, y_true_classes
        except Exception as e:
            print(f"Error during evaluation: {e}")
            return None, None, None
    
    def plot_training_history(self):
        """
        Plot training history.
        Demonstrates data visualization.
        """
        if self.history is None:
            print("No training history available!")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot confusion matrix.
        Demonstrates evaluation visualization.
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=range(10), yticklabels=range(10))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_sample(self, x_sample):
        """
        Predict a single sample.
        Demonstrates model inference.
        """
        if len(x_sample.shape) == 2:
            x_sample = x_sample.reshape(1, 28, 28, 1)
        
        prediction = self.model.predict(x_sample)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)
        
        return predicted_class, confidence

class DigitRecognitionPipeline:
    """
    Main pipeline class that orchestrates the entire process.
    Demonstrates software engineering principles and error handling.
    """
    
    def __init__(self):
        """Initialize the pipeline."""
        self.data_loader = MNISTDataLoader()
        self.model = CNNDigitRecognizer()
        self.results = {}
    
    def run_complete_pipeline(self):
        """
        Run the complete digit recognition pipeline.
        Demonstrates comprehensive workflow management.
        """
        print("=" * 60)
        print("HANDWRITTEN DIGIT RECOGNITION PIPELINE")
        print("=" * 60)
        
        # Step 1: Load and preprocess data
        print("\n1. Loading and Preprocessing Data...")
        if not self.data_loader.load_data():
            return False
        
        if not self.data_loader.preprocess_data():
            return False
        
        # Visualize sample data
        self.data_loader.visualize_samples()
        
        # Step 2: Split data for validation
        print("\n2. Preparing Data for Training...")
        from sklearn.model_selection import train_test_split
        
        x_train, x_val, y_train, y_val = train_test_split(
            self.data_loader.x_train, self.data_loader.y_train,
            test_size=0.2, random_state=42
        )
        
        print(f"Training set: {x_train.shape[0]} samples")
        print(f"Validation set: {x_val.shape[0]} samples")
        print(f"Test set: {self.data_loader.x_test.shape[0]} samples")
        
        # Step 3: Build and train model
        print("\n3. Building and Training CNN Model...")
        if not self.model.build_model():
            return False
        
        if not self.model.train_model(x_train, y_train, x_val, y_val, epochs=15):
            return False
        
        # Step 4: Evaluate model
        print("\n4. Evaluating Model...")
        test_accuracy, y_pred, y_true = self.model.evaluate_model(
            self.data_loader.x_test, self.data_loader.y_test
        )
        
        if test_accuracy is None:
            return False
        
        # Step 5: Visualize results
        print("\n5. Generating Visualizations...")
        self.model.plot_training_history()
        self.model.plot_confusion_matrix(y_true, y_pred)
        
        # Step 6: Save results
        self.results = {
            'test_accuracy': test_accuracy,
            'predictions': y_pred,
            'true_labels': y_true
        }
        
        # Save the model
        self.model.model.save('mnist_cnn_model.h5')
        print("\nModel saved as 'mnist_cnn_model.h5'")
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"Final Test Accuracy: {test_accuracy:.4f}")
        print("=" * 60)
        
        return True
    
    def demonstrate_prediction(self, num_samples=5):
        """
        Demonstrate predictions on random test samples.
        """
        print("\nDemonstrating Predictions on Random Test Samples:")
        print("-" * 50)
        
        # Get random indices
        random_indices = np.random.choice(
            len(self.data_loader.x_test), num_samples, replace=False
        )
        
        for i, idx in enumerate(random_indices):
            # Get sample
            sample = self.data_loader.x_test[idx]
            true_label = np.argmax(self.data_loader.y_test[idx])
            
            # Make prediction
            pred_class, confidence = self.model.predict_sample(sample)
            
            print(f"Sample {i+1}:")
            print(f"  True Label: {true_label}")
            print(f"  Predicted Label: {pred_class}")
            print(f"  Confidence: {confidence:.4f}")
            print(f"  Correct: {'✓' if pred_class == true_label else '✗'}")
            print()

def main():
    """
    Main function to run the handwritten digit recognition project.
    Demonstrates Python programming fundamentals and project structure.
    """
    try:
        # Create and run the pipeline
        pipeline = DigitRecognitionPipeline()
        
        if pipeline.run_complete_pipeline():
            # Demonstrate predictions
            pipeline.demonstrate_prediction()
            
            print("\nProject completed successfully!")
            print("Generated files:")
            print("- mnist_samples.png: Sample MNIST images")
            print("- training_history.png: Training curves")
            print("- confusion_matrix.png: Model performance matrix")
            print("- mnist_cnn_model.h5: Trained CNN model")
        else:
            print("Pipeline failed to complete successfully.")
    
    except Exception as e:
        print(f"An error occurred in the main function: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

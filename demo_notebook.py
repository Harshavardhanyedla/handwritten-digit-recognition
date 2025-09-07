"""
Interactive Demo Script for Handwritten Digit Recognition
=======================================================

This script provides an interactive demonstration of the trained model
and allows users to test the system with sample predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
from handwritten_digit_recognition import DigitRecognitionPipeline
import warnings
warnings.filterwarnings('ignore')

def interactive_demo():
    """
    Run an interactive demonstration of the digit recognition system.
    """
    print("=" * 60)
    print("HANDWRITTEN DIGIT RECOGNITION - INTERACTIVE DEMO")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = DigitRecognitionPipeline()
    
    # Load and preprocess data
    print("\nLoading MNIST dataset...")
    if not pipeline.data_loader.load_data():
        print("Failed to load data!")
        return
    
    if not pipeline.data_loader.preprocess_data():
        print("Failed to preprocess data!")
        return
    
    # Try to load existing model
    try:
        print("\nLoading pre-trained model...")
        pipeline.model.model = tf.keras.models.load_model('mnist_cnn_model.h5')
        print("Pre-trained model loaded successfully!")
    except:
        print("No pre-trained model found. Training a new model...")
        # Train a quick model for demo
        from sklearn.model_selection import train_test_split
        x_train, x_val, y_train, y_val = train_test_split(
            pipeline.data_loader.x_train, pipeline.data_loader.y_train,
            test_size=0.2, random_state=42
        )
        
        if pipeline.model.build_model():
            pipeline.model.train_model(x_train, y_train, x_val, y_val, epochs=5)
    
    # Interactive prediction demo
    print("\n" + "=" * 60)
    print("INTERACTIVE PREDICTION DEMO")
    print("=" * 60)
    
    while True:
        print("\nOptions:")
        print("1. Predict random test samples")
        print("2. Predict specific digit samples")
        print("3. Show model performance summary")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            predict_random_samples(pipeline)
        elif choice == '2':
            predict_specific_digits(pipeline)
        elif choice == '3':
            show_performance_summary(pipeline)
        elif choice == '4':
            print("Thank you for using the demo!")
            break
        else:
            print("Invalid choice. Please try again.")

def predict_random_samples(pipeline, num_samples=5):
    """
    Predict random test samples and display results.
    """
    print(f"\nPredicting {num_samples} random test samples...")
    
    # Get random indices
    random_indices = np.random.choice(
        len(pipeline.data_loader.x_test), num_samples, replace=False
    )
    
    # Create visualization
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    if num_samples == 1:
        axes = [axes]
    
    for i, idx in enumerate(random_indices):
        # Get sample
        sample = pipeline.data_loader.x_test[idx]
        true_label = np.argmax(pipeline.data_loader.y_test[idx])
        
        # Make prediction
        pred_class, confidence = pipeline.model.predict_sample(sample)
        
        # Display
        axes[i].imshow(sample.reshape(28, 28), cmap='gray')
        axes[i].set_title(f'True: {true_label}\nPred: {pred_class}\nConf: {confidence:.3f}')
        axes[i].axis('off')
        
        # Color coding
        color = 'green' if pred_class == true_label else 'red'
        axes[i].set_title(f'True: {true_label}\nPred: {pred_class}\nConf: {confidence:.3f}', 
                         color=color)
    
    plt.tight_layout()
    plt.savefig('demo_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print detailed results
    print("\nDetailed Results:")
    print("-" * 40)
    for i, idx in enumerate(random_indices):
        sample = pipeline.data_loader.x_test[idx]
        true_label = np.argmax(pipeline.data_loader.y_test[idx])
        pred_class, confidence = pipeline.model.predict_sample(sample)
        
        status = "✓ CORRECT" if pred_class == true_label else "✗ INCORRECT"
        print(f"Sample {i+1}: True={true_label}, Predicted={pred_class}, "
              f"Confidence={confidence:.4f} - {status}")

def predict_specific_digits(pipeline):
    """
    Allow user to select specific digits to predict.
    """
    print("\nAvailable digits: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9")
    
    try:
        digit = int(input("Enter a digit (0-9): "))
        if digit < 0 or digit > 9:
            print("Invalid digit! Please enter 0-9.")
            return
        
        # Find samples of the specified digit
        digit_indices = np.where(np.argmax(pipeline.data_loader.y_test, axis=1) == digit)[0]
        
        if len(digit_indices) == 0:
            print(f"No samples found for digit {digit}")
            return
        
        # Select random samples of this digit
        num_samples = min(5, len(digit_indices))
        selected_indices = np.random.choice(digit_indices, num_samples, replace=False)
        
        print(f"\nPredicting {num_samples} samples of digit '{digit}':")
        
        # Create visualization
        fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
        if num_samples == 1:
            axes = [axes]
        
        correct_predictions = 0
        
        for i, idx in enumerate(selected_indices):
            sample = pipeline.data_loader.x_test[idx]
            true_label = np.argmax(pipeline.data_loader.y_test[idx])
            pred_class, confidence = pipeline.model.predict_sample(sample)
            
            if pred_class == true_label:
                correct_predictions += 1
            
            # Display
            axes[i].imshow(sample.reshape(28, 28), cmap='gray')
            color = 'green' if pred_class == true_label else 'red'
            axes[i].set_title(f'True: {true_label}\nPred: {pred_class}\nConf: {confidence:.3f}', 
                             color=color)
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'demo_digit_{digit}_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        accuracy = correct_predictions / num_samples
        print(f"\nAccuracy for digit '{digit}': {accuracy:.2%} ({correct_predictions}/{num_samples})")
        
    except ValueError:
        print("Invalid input! Please enter a number.")

def show_performance_summary(pipeline):
    """
    Display model performance summary.
    """
    print("\n" + "=" * 50)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 50)
    
    # Evaluate on test set
    test_loss, test_accuracy = pipeline.model.model.evaluate(
        pipeline.data_loader.x_test, pipeline.data_loader.y_test, verbose=0
    )
    
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Get predictions for detailed analysis
    y_pred = pipeline.model.model.predict(pipeline.data_loader.x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(pipeline.data_loader.y_test, axis=1)
    
    # Per-digit accuracy
    print("\nPer-Digit Accuracy:")
    print("-" * 30)
    for digit in range(10):
        digit_mask = y_true_classes == digit
        if np.sum(digit_mask) > 0:
            digit_accuracy = np.mean(y_pred_classes[digit_mask] == digit)
            count = np.sum(digit_mask)
            print(f"Digit {digit}: {digit_accuracy:.3f} ({count} samples)")
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix - Test Set')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig('demo_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def quick_test():
    """
    Quick test function for demonstration purposes.
    """
    print("Running quick test...")
    
    # Initialize and run pipeline
    pipeline = DigitRecognitionPipeline()
    
    if pipeline.data_loader.load_data() and pipeline.data_loader.preprocess_data():
        # Quick training for demo
        from sklearn.model_selection import train_test_split
        x_train, x_val, y_train, y_val = train_test_split(
            pipeline.data_loader.x_train, pipeline.data_loader.y_train,
            test_size=0.2, random_state=42
        )
        
        if pipeline.model.build_model():
            print("Training model for 3 epochs...")
            pipeline.model.train_model(x_train, y_train, x_val, y_val, epochs=3)
            
            # Quick evaluation
            test_accuracy, _, _ = pipeline.model.evaluate_model(
                pipeline.data_loader.x_test, pipeline.data_loader.y_test
            )
            
            print(f"\nQuick Test Results:")
            print(f"Test Accuracy: {test_accuracy:.4f}")
            
            # Show some predictions
            predict_random_samples(pipeline, 3)

if __name__ == "__main__":
    import tensorflow as tf
    
    print("Choose demo mode:")
    print("1. Interactive Demo (requires pre-trained model)")
    print("2. Quick Test (trains a small model)")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == '1':
        interactive_demo()
    elif choice == '2':
        quick_test()
    else:
        print("Invalid choice. Running quick test...")
        quick_test()

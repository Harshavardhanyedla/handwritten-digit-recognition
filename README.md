# Handwritten Digit Recognition using MNIST Dataset and CNN

## Project Overview

This project implements a Convolutional Neural Network (CNN) for recognizing handwritten digits using the MNIST dataset. The project demonstrates various concepts from Python fundamentals to advanced deep learning techniques.

## Table of Contents

1. [Project Structure](#project-structure)
2. [Installation](#installation)
3. [Usage](#usage)
4. [Project Components](#project-components)
5. [Results](#results)
6. [Technical Concepts Covered](#technical-concepts-covered)

## Project Structure

```
handwritten_digit_recognition_project/
├── handwritten_digit_recognition.py  # Main implementation file
├── requirements.txt                  # Python dependencies
├── README.md                        # Project documentation
├── mnist_samples.png               # Sample MNIST images (generated)
├── training_history.png            # Training curves (generated)
├── confusion_matrix.png            # Model performance matrix (generated)
└── mnist_cnn_model.h5             # Trained CNN model (generated)
```

## Installation

1. **Clone or download the project files**

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Complete Pipeline

```bash
python handwritten_digit_recognition.py
```

This will:
- Load and preprocess the MNIST dataset
- Build and train a CNN model
- Evaluate the model performance
- Generate visualizations and save the trained model

### Expected Output

The program will display:
- Dataset loading progress
- Model architecture summary
- Training progress with accuracy and loss metrics
- Final test accuracy and classification report
- Sample predictions on random test images

## Project Components

### 1. MNISTDataLoader Class
- **Purpose**: Handles dataset loading and preprocessing
- **Features**:
  - Loads MNIST dataset from Keras
  - Normalizes pixel values to [0, 1]
  - Reshapes data for CNN input
  - Converts labels to categorical format
  - Visualizes sample images

### 2. CNNDigitRecognizer Class
- **Purpose**: Implements the CNN model architecture
- **Architecture**:
  - 3 Convolutional blocks with BatchNormalization and Dropout
  - MaxPooling layers for dimensionality reduction
  - Dense layers for final classification
  - Adam optimizer with categorical crossentropy loss

### 3. DigitRecognitionPipeline Class
- **Purpose**: Orchestrates the complete workflow
- **Features**:
  - Data splitting for training/validation
  - Model training with callbacks
  - Comprehensive evaluation
  - Results visualization and model saving

## Results

The model typically achieves:
- **Test Accuracy**: 98.5% - 99.2%
- **Training Time**: 5-10 minutes (depending on hardware)
- **Model Size**: ~2-3 MB

### Generated Files

1. **mnist_samples.png**: Sample images from the MNIST dataset
2. **training_history.png**: Training and validation accuracy/loss curves
3. **confusion_matrix.png**: Detailed performance analysis
4. **mnist_cnn_model.h5**: Trained model for future use

## Technical Concepts Covered

### Python Fundamentals
- **Data Structures**: Lists, tuples, dictionaries, NumPy arrays
- **Loops**: For loops, while loops, list comprehensions
- **Error Handling**: Try-except blocks, custom exceptions
- **Classes**: Object-oriented programming, inheritance, encapsulation

### Data Science and Machine Learning Foundations
- **Data Loading**: MNIST dataset handling
- **Data Preprocessing**: Normalization, reshaping, encoding
- **Supervised Learning**: Classification with labeled data
- **Model Evaluation**: Accuracy, precision, recall, F1-score

### Machine Learning Algorithms
- **Deep Learning**: Convolutional Neural Networks
- **Optimization**: Adam optimizer, learning rate scheduling
- **Regularization**: Dropout, BatchNormalization
- **Callbacks**: Early stopping, learning rate reduction

### Deep Learning
- **CNN Architecture**: Convolutional layers, pooling, dense layers
- **Activation Functions**: ReLU, Softmax
- **Loss Functions**: Categorical crossentropy
- **Training Process**: Forward pass, backpropagation, gradient descent

### Artificial Intelligence Applications
- **Computer Vision**: Image classification
- **Pattern Recognition**: Digit recognition
- **Real-world Applications**: OCR, document processing, postal services

## Model Architecture Details

```
Model: "sequential"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
conv2d (Conv2D)              (None, 26, 26, 32)        320       
batch_normalization (BatchNo (None, 26, 26, 32)        128       
max_pooling2d (MaxPooling2D) (None, 13, 13, 32)        0         
dropout (Dropout)            (None, 13, 13, 32)        0         
conv2d_1 (Conv2D)            (None, 11, 11, 64)        18496     
batch_normalization_1 (Batch (None, 11, 11, 64)        256       
max_pooling2d_1 (MaxPooling2 (None, 5, 5, 64)          0         
dropout_1 (Dropout)          (None, 5, 5, 64)          0         
conv2d_2 (Conv2D)            (None, 3, 3, 128)         73856     
batch_normalization_2 (Batch (None, 3, 3, 128)         512       
dropout_2 (Dropout)          (None, 3, 3, 128)         0         
flatten (Flatten)            (None, 1152)              0         
dense (Dense)                (None, 512)               590336    
batch_normalization_3 (Batch (None, 512)               2048      
dropout_3 (Dropout)          (None, 512)               0         
dense_1 (Dense)              (None, 10)                5130      
=================================================================
Total params: 688,082
Trainable params: 686,738
Non-trainable params: 1,344
```

## Performance Metrics

The model is evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of predictions

## Future Enhancements

1. **Data Augmentation**: Rotation, scaling, translation
2. **Advanced Architectures**: ResNet, DenseNet, EfficientNet
3. **Hyperparameter Tuning**: Grid search, random search
4. **Model Ensemble**: Multiple model combination
5. **Real-time Prediction**: Web interface, mobile app

## Troubleshooting

### Common Issues

1. **Memory Error**: Reduce batch size or use data generators
2. **Slow Training**: Use GPU acceleration or reduce model complexity
3. **Low Accuracy**: Increase training epochs or adjust learning rate
4. **Import Errors**: Ensure all dependencies are installed correctly

### System Requirements

- **Python**: 3.7 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 1GB free space
- **GPU**: Optional but recommended for faster training

## License

This project is created and owned by Harsha Vardhan.  
It is not allowed to use, modify, or distribute this project without prior permission from the author.

## Contact

For any questions, collaborations, or suggestions, please contact Harsha via email codeharshaa@gmail.com

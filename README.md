# Facial Emotion Recognition Using Deep Learning

## Deployed App [https://emotionsapp.streamlit.app/]

## Project Overview

This project focuses on developing a deep learning model capable of
recognizing human emotions from facial expressions. Using a Convolutional
Neural Network (CNN), the model classifies facial images into seven
different emotion categories.

The project demonstrates the application of computer vision and deep
learning techniques to facial emotion recognition.

## Project Objectives

- Develop a deep learning model for facial emotion classification.
- Preprocess and prepare facial images for model training.
- Identify patterns in facial expressions using CNNs.
- Evaluate model performance across different emotion categories.
- Visualize actual and predicted emotions.

## Emotion Categories

The model classifies facial expressions into seven categories:

| Emotion | Label |
|---------|-------|
| 😠 Angry | Angry |
| 🤢 Disgust | Disgust |
| 😨 Fear | Fear |
| 😊 Happy | Happy |
| 😐 Neutral | Neutral |
| 😢 Sad | Sad |
| 😲 Surprise | Surprise |

## Dataset

The project uses the FER-2013 (Facial Expression Recognition 2013)
dataset, which contains grayscale facial images categorized into
seven different emotions.

- Image dimensions: 48 × 48 pixels
- Image format: Grayscale
- Number of classes: 7
- Task: Multiclass image classification

Dataset source: [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

## Methodology

### 1. Data Exploration

- Explore the distribution of emotion categories.
- Visualize sample images from each class.
- Examine potential class imbalance.

### 2. Data Preprocessing

- Load training and testing images.
- Resize images to consistent dimensions.
- Normalize pixel values.
- Prepare emotion labels for multiclass classification.

### 3. Model Development

A Convolutional Neural Network (CNN) is used to automatically extract
relevant facial features and classify images into emotion categories.

The CNN learns visual patterns associated with different facial
expressions through convolutional layers and produces predictions
for the seven emotion classes.

### 4. Model Evaluation

Model performance is evaluated using:

- Classification accuracy
- Training and validation accuracy
- Training and validation loss
- Confusion matrix
- Actual versus predicted emotion visualizations

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Potential Applications

- Human-computer interaction
- Customer experience analysis
- Interactive applications
- Facial expression analysis
- Computer vision research

## Limitations

- Imbalanced distribution of emotion categories.
- Similar facial expressions between different emotions.
- Low resolution of the input images.
- Sensitivity to lighting conditions and facial orientation.
- Limited generalization to real-world images.
- Facial expressions do not necessarily reflect a person's
  actual emotional state.

## Future Improvements

- Apply additional data augmentation techniques.
- Experiment with transfer learning and pretrained models.
- Improve classification of underrepresented emotion categories.
- Optimize model architecture and hyperparameters.
- Implement real-time facial expression recognition using a webcam.
- Deploy the model through an interactive web application.

## Author

**Sara Dhaif**

Data Science and Business Analytics Graduate

- [GitHub](https://github.com/saradhaif)
- [Portfolio](https://saradhaif.github.io/)

# Aerial Object Classification: Bird vs Drone

## Project Overview
This project uses Deep Learning and Transfer Learning to classify aerial images into two categories: **Bird** and **Drone**.


## 🚀 Live Demo

Try the application here:

[Open Bird vs Drone Classifier](https://aerial-object-classification-4arm74d5ehjbwnfbqpgbex.streamlit.app/)


The model is built using MobileNetV2 and TensorFlow/Keras. A Streamlit web application allows users to upload an image and receive a classification prediction with confidence.

## Objectives
- Classify aerial images into Bird or Drone categories.
- Apply Transfer Learning using MobileNetV2.
- Evaluate model performance using test data.
- Develop an interactive web application.

## Technologies Used
- Python
- TensorFlow and Keras
- MobileNetV2
- NumPy
- Matplotlib
- Streamlit
- Google Colab

## Dataset

Total images: 3,319

| Dataset | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |

## Model Architecture
MobileNetV2 with:
- Pretrained ImageNet weights
- Frozen base model
- Global Average Pooling
- Dropout (0.3)
- Sigmoid output layer

Image input size: 224 × 224 pixels.

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 95.42% |
| Validation Accuracy | 94.80% |
| Test Accuracy | 96.28% |

## Web Application Features
- Upload JPG, JPEG and PNG images.
- Predict Bird or Drone.
- Display prediction confidence.
- Interactive Streamlit interface.

## Project Structure
```text
Aerial-Object-Classification/
│
├── app.py
├── README.md
├── requirements.txt
├── notebooks/
│   └── aerial_classification.ipynb
└── model/
    └── bird_drone_mobilenetv2.keras
```

*Note: Add the notebook and model file to these folders when you prepare them. The trained model is currently saved in Google Drive.*

## Future Scope
- Implement YOLO-based object detection.
- Improve drone detection performance.
- Explore real-time aerial object detection.

## Author
Developed as a Deep Learning project using Python and TensorFlow.

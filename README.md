# Sign Language Interpreter

A deep learning-based ASL alphabet recognition system that classifies hand gestures through a live webcam.

## Features
- Real-time hand gesture classification.
- Recognition of 26 ASL alphabet classes (A–Z).
- MobileNetV2-based deep learning model.
- Webcam integration using OpenCV.
- Model evaluation using precision, recall and F1-score.

## Technologies
- Python
- TensorFlow & Keras
- MobileNetV2
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib

## Model Performance
- Validation Accuracy: 90.99%
- Validation Images: 15,600

Note: Validation accuracy does not guarantee the same accuracy in real-world webcam conditions. Some gestures may be misclassified.

## Project Files
- `train_model.py` – Trains the model.
- `evaluate_model.py` – Evaluates model performance.
- `predict_live.py` – Runs real-time webcam predictions.
- `sign_model.keras` – Trained model.
- `class_names.json` – Class labels.
- `requirements.txt` – Required Python libraries.

## Dataset
The model was trained on an ASL alphabet image dataset containing 26 classes (A–Z). The dataset is not included in this repository.

## Limitations
This project recognises static alphabet gestures. It does not translate complete sign language sentences or recognise dynamic signs.

## Screenshots

### Live Prediction Examples

![Prediction 1](Screenshot%202026-12-14%20180728.png)
![Prediction 2](Screenshot%202026-12-14%20180803.png)
![Prediction 3](Screenshot%202026-12-14%20180827.png)
![Prediction 4](Screenshot%202026-12-14%20180953.png)

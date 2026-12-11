# Sign Language Interpreter

A real-time ASL (American Sign Language) alphabet recognition system built using Python, OpenCV, TensorFlow and MobileNetV2.

The project uses a trained deep learning model to recognise hand gestures captured through a webcam and display the predicted alphabet on screen.

## Features

- Real-time webcam-based hand gesture recognition.
- Deep learning-based alphabet classification.
- MobileNetV2 transfer learning.
- Image preprocessing and data augmentation.
- Prediction stabilisation using a rolling history of predictions.
- Confidence-based prediction display.

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- MobileNetV2
- CNN (Convolutional Neural Network)

## Project Workflow

1. Collect and prepare ASL alphabet image data.
2. Resize and preprocess images to 224 × 224 pixels.
3. Apply image augmentation to improve training data variation.
4. Train a MobileNetV2-based classification model.
5. Save the trained model as `sign_model.h5`.
6. Capture live video using OpenCV.
7. Extract a fixed region of interest from the webcam frame.
8. Pass the processed image to the trained model.
9. Display the predicted alphabet with confidence-based filtering and prediction history.

## Project Structure

```text
Sign-Language-Interpreter/
│
├── capture_images.py
├── check_model.py
├── collect_sign_data.py
├── hand_tracking.py
├── pre_processing.py
├── predict_live.py
├── train_model.py
├── test_camera.py
├── test_dataset.py
├── sign_language_data.csv
├── sign_model.h5
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Pranjal-png0/Sign-Language-Interpreter.git
```

2. Navigate to the project directory:

```bash
cd Sign-Language-Interpreter
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

To start real-time sign language alphabet recognition:

```bash
python predict_live.py
```

Make sure your webcam is connected and `sign_model.h5` is present in the project directory.

Press `Esc` to close the webcam window.

## Model Training

The model can be trained using:

```bash
python train_model.py
```

The training script expects the ASL image dataset in the following directory structure:

```text
archive/
└── asl_alphabet_train/
    └── asl_alphabet_train/
        ├── A/
        ├── B/
        ├── C/
        └── ...
```

The trained model is saved as `sign_model.h5`.

## Limitations

- The current implementation focuses on alphabet-level gesture recognition.
- Recognition depends on webcam quality, lighting and hand positioning.
- The project does not currently perform continuous sentence translation.

## Future Improvements

- Improve prediction accuracy and stability.
- Expand gesture recognition capabilities.
- Develop a graphical user interface.
- Explore sentence-level sign language translation.

## Author

Pranjal Salve

GitHub: https://github.com/Pranjal-png0

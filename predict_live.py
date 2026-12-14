import json
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

def main():
    if not Path("sign_model.keras").is_file() or not Path("class_names.json").is_file():
        raise SystemExit("Train the model first: sign_model.keras and class_names.json are required.")
    labels = json.loads(Path("class_names.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model("sign_model.keras", compile=False)
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Cannot open webcam. Check camera permissions or try another camera index.")
    history, sentence = deque(maxlen=12), ""
    current = "Uncertain"
    confidence = 0.0
    prep = tf.keras.applications.mobilenet_v2.preprocess_input
    print("SPACE=add letter | BACKSPACE=delete | C=clear | Q=quit")
    while True:
        ok, frame = cam.read()
        if not ok:
            print("Could not read webcam frame.")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        size = min(300, h - 40, w - 40)
        x1, y1 = (w-size)//2, (h-size)//2
        x2, y2 = x1+size, y1+size
        roi = frame[y1:y2, x1:x2]
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224)).astype(np.float32)
        batch = np.expand_dims(prep(rgb), axis=0)
        probs = model.predict(batch, verbose=0)[0]
        history.append(probs)
        avg = np.mean(np.stack(history), axis=0)
        idx = int(np.argmax(avg))
        confidence = float(avg[idx])
        current = labels[idx] if confidence >= 0.70 else "Uncertain"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (60,220,100), 2)
        cv2.putText(frame, f"Prediction: {current}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60,220,100), 2)
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (20,75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.putText(frame, f"Text: {sentence[-35:]}", (20,h-25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.imshow("SignSense - Live Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32 and current in labels:
            sentence += current
        elif key in (8, 127):
            sentence = sentence[:-1]
        elif key == ord("c"):
            sentence = ""
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

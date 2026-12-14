import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="archive/asl_alphabet_train/asl_alphabet_train")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()
    if not Path("sign_model.keras").is_file() or not Path("class_names.json").is_file():
        raise SystemExit("Run train_model.py first; sign_model.keras and class_names.json are required.")
    names = json.loads(Path("class_names.json").read_text(encoding="utf-8"))
    gen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=0.20)
    data = gen.flow_from_directory(
        a.data, target_size=(224, 224), batch_size=a.batch_size,
        class_mode="categorical", subset="validation", seed=42, shuffle=False)
    observed = [n for n, i in sorted(data.class_indices.items(), key=lambda x: x[1])]
    if observed != names:
        raise SystemExit("Class folders/order differ from training. Use the same dataset folder.")
    model = tf.keras.models.load_model("sign_model.keras", compile=False)
    pred = np.argmax(model.predict(data, verbose=1), axis=1)
    truth = data.classes
    report = classification_report(truth, pred, target_names=names, digits=4, zero_division=0)
    print(report)
    Path("evaluation_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(truth, pred, labels=range(len(names)))
    side = max(10, len(names) * 0.45)
    fig, ax = plt.subplots(figsize=(side, side))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False)
    ax.set_title("SignSense - Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=180)
    print("Saved evaluation_report.txt and confusion_matrix.png")

if __name__ == "__main__":
    main()

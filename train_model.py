import argparse, json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG = (224, 224)
SEED = 42

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="archive/asl_alphabet_train/asl_alphabet_train")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()
    if not Path(a.data).is_dir():
        raise SystemExit(f"Dataset folder not found: {a.data}\nUse --data archive/asl_alphabet_train/asl_alphabet_train")

    prep = tf.keras.applications.mobilenet_v2.preprocess_input
    train_gen = ImageDataGenerator(
        preprocessing_function=prep, validation_split=0.20,
        rotation_range=8, zoom_range=0.12,
        width_shift_range=0.08, height_shift_range=0.08
        # No horizontal_flip: mirroring can change sign orientation.
    )
    valid_gen = ImageDataGenerator(preprocessing_function=prep, validation_split=0.20)
    train = train_gen.flow_from_directory(
        a.data, target_size=IMG, batch_size=a.batch_size,
        class_mode="categorical", subset="training", seed=SEED, shuffle=True)
    valid = valid_gen.flow_from_directory(
        a.data, target_size=IMG, batch_size=a.batch_size,
        class_mode="categorical", subset="validation", seed=SEED, shuffle=False)

    names = [n for n, i in sorted(train.class_indices.items(), key=lambda x: x[1])]
    with open("class_names.json", "w", encoding="utf-8") as f:
        json.dump(names, f, indent=2)
    print("Classes:", names, "| train:", train.samples, "| validation:", valid.samples)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(len(names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint("sign_model.keras", monitor="val_accuracy",
                                           save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                             patience=2, min_lr=1e-7)
    ]
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    print("\\nPhase 1: train classification head")
    model.fit(train, validation_data=valid, epochs=a.epochs, callbacks=callbacks)

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    print("\\nPhase 2: fine-tune final MobileNetV2 layers")
    model.fit(train, validation_data=valid, epochs=max(3, a.epochs // 2),
              callbacks=callbacks)

    # Reload the best checkpoint so the final file is the best validation model.
    best = tf.keras.models.load_model("sign_model.keras", compile=False)
    best.save("sign_model.keras")
    print("\\nDone: sign_model.keras and class_names.json created.")

if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import tensorflow as tf


OUTPUT_PATH = Path(__file__).resolve().with_name("modelo_cnn_mnist.keras")


def build_cnn():
    inputs = tf.keras.layers.Input(shape=(28, 28, 1), name="Input")
    conv1 = tf.keras.layers.Conv2D(
        32, kernel_size=3, activation="relu", strides=1,
        padding="same", name="Convolucion_1"
    )(inputs)
    pool1 = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2), name="Pooling_1"
    )(conv1)
    conv2 = tf.keras.layers.Conv2D(
        64, kernel_size=3, activation="relu", strides=1,
        padding="same", name="Convolucion_2"
    )(pool1)
    pool2 = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2), name="Pooling_2"
    )(conv2)
    flat = tf.keras.layers.Flatten(name="Flatten")(pool2)
    outputs = tf.keras.layers.Dense(
        10, activation="softmax", name="Densa"
    )(flat)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def main():
    tf.keras.utils.set_random_seed(42)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = (x_train[..., np.newaxis].astype(np.float32) / 255.0)
    x_test = (x_test[..., np.newaxis].astype(np.float32) / 255.0)

    model = build_cnn()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 10)
    assert x_train.shape == (60000, 28, 28, 1)
    assert x_test.shape == (10000, 28, 28, 1)

    history = model.fit(
        x_train,
        y_train,
        epochs=30,
        batch_size=32,
        validation_data=(x_test, y_test),
        verbose=0,
    )

    model.save(OUTPUT_PATH)
    train_loss = float(history.history["loss"][-1])
    train_accuracy = float(history.history["accuracy"][-1])
    val_loss = float(history.history["val_loss"][-1])
    val_accuracy = float(history.history["val_accuracy"][-1])
    print(
        f"Modelo guardado: {OUTPUT_PATH}\n"
        f"Train - accuracy: {train_accuracy:.4f}, loss: {train_loss:.4f}\n"
        f"Val   - accuracy: {val_accuracy:.4f}, loss: {val_loss:.4f}"
    )


if __name__ == "__main__":
    main()

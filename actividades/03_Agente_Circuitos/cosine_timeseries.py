"""Vista Streamlit para aproximar una señal cosenoidal con una red densa SELU."""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from sklearn.model_selection import train_test_split


def build_cosine_model(
    hidden_layers: int,
    neurons: int,
    final_neurons: int,
    activation: str,
) -> tf.keras.Sequential:
    """Construye una red Sequential configurable con una capa de salida lineal."""
    hidden_sizes = [neurons] * (hidden_layers - 1) + [final_neurons]
    model_cos = tf.keras.Sequential(
        [tf.keras.layers.Input(shape=(1,))]
        + [
            tf.keras.layers.Dense(units, activation=activation)
            for units in hidden_sizes
        ]
        + [tf.keras.layers.Dense(1)]
    )
    model_cos.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )
    return model_cos


def render_cosine_tab(tab) -> None:
    """Muestra el entrenamiento SELU y sus resultados en la pestaña de Streamlit."""
    with tab:
        st.subheader("Ajuste de regresión del coseno")
        st.write(
            "La red aprende y(t) = cos(2πft) con 4000 muestras entre −2 y 2 segundos "
            "y una frecuencia de muestreo de 1000 Hz."
        )
        st.markdown(
            """
### ¿Qué aprende la red?

Cada entrada es un tiempo `t` y la respuesta esperada es la amplitud del coseno en ese
instante. Las capas densas transforman ese tiempo en una predicción y el entrenamiento
minimiza el error cuadrático medio (MSE) entre la señal real y la aproximada.

Esto es **regresión e interpolación**, no pronóstico temporal: los puntos de prueba se
mezclan al azar dentro del mismo intervalo de tiempo. La red no recibe una secuencia
anterior para predecir el siguiente tramo.
"""
        )
        frequency_column, epochs_column, layers_column, neurons_column = st.columns(4)
        with frequency_column:
            frequency = st.slider(
                "Frecuencia base f (Hz)",
                min_value=0.5,
                max_value=5.0,
                value=2.0,
                step=0.1,
                key="cosine_frequency",
            )
        with epochs_column:
            epochs = st.slider(
                "Épocas",
                min_value=1,
                max_value=300,
                value=200,
                key="cosine_epochs",
            )
        with layers_column:
            hidden_layers = st.slider(
                "Capas ocultas Dense",
                min_value=1,
                max_value=5,
                value=4,
                key="cosine_hidden_layers",
            )
        with neurons_column:
            neurons = st.slider(
                "Neuronas en las capas anteriores a la última",
                min_value=8,
                max_value=256,
                value=64,
                step=8,
                key="cosine_neurons",
                disabled=hidden_layers == 1,
            )

        final_neurons_column, activation_column = st.columns(2)
        with final_neurons_column:
            final_neurons = st.slider(
                "Neuronas en la última capa oculta",
                min_value=8,
                max_value=256,
                value=32,
                step=8,
                key="cosine_final_neurons",
            )
        with activation_column:
            activation = st.selectbox(
                "Función de activación",
                options=["selu", "tanh", "relu", "linear"],
                index=0,
                key="cosine_activation",
            )
        if activation == "linear":
            st.info(
                "Con activaciones lineales, las capas Dense equivalen a una transformación "
                "lineal y no pueden reproducir la forma periódica del coseno."
            )

        if st.button("Entrenar modelo", key="train_cosine_model", type="primary"):
            sampling_frequency = 1000
            x = np.arange(-2, 2, 1 / sampling_frequency)
            y = np.cos(2 * np.pi * frequency * x)
            X = x.reshape(-1, 1)
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
            )

            tf.keras.utils.set_random_seed(42)
            model_cos = build_cosine_model(
                hidden_layers,
                neurons,
                final_neurons,
                activation,
            )
            with st.spinner(f"Entrenando la red durante {epochs} épocas..."):
                history = model_cos.fit(
                    X_train,
                    y_train,
                    epochs=epochs,
                    batch_size=32,
                    validation_data=(X_test, y_test),
                    verbose=0,
                )
                y_pred = model_cos.predict(X, verbose=0)
                y_test_pred = model_cos.predict(X_test, verbose=0).reshape(-1)
                mse = float(np.mean(np.square(y_test - y_test_pred)))

            st.session_state["cosine_mlp_model"] = model_cos
            st.session_state["cosine_mlp_history"] = history.history
            st.session_state["cosine_mlp_x"] = x
            st.session_state["cosine_mlp_y"] = y
            st.session_state["cosine_mlp_X_test"] = X_test
            st.session_state["cosine_mlp_y_test"] = y_test
            st.session_state["cosine_mlp_predictions"] = y_pred
            st.session_state["cosine_mlp_mse"] = mse
            st.session_state["cosine_mlp_training_config"] = {
                "frequency": frequency,
                "epochs": epochs,
                "hidden_layers": hidden_layers,
                "neurons": neurons,
                "final_neurons": final_neurons,
                "activation": activation,
            }

        if "cosine_mlp_model" not in st.session_state:
            st.info("Presiona «Entrenar modelo» para ajustar y graficar la señal.")
            return

        config = st.session_state["cosine_mlp_training_config"]
        hidden_sizes = [config["neurons"]] * (config["hidden_layers"] - 1) + [
            config["final_neurons"]
        ]
        st.metric("MSE final en prueba", f"{st.session_state['cosine_mlp_mse']:.6f}")
        st.caption(
            f"Último entrenamiento: f = {config['frequency']:.1f} Hz, "
            f"{config['epochs']} épocas, arquitectura "
            f"{'-'.join(str(units) for units in hidden_sizes)}-1, activación "
            f"{config['activation']}, Adam(0.001) y batch_size=32."
        )

        loss_column, prediction_column = st.columns(2, gap="large")
        with loss_column:
            st.markdown("**Curva de aprendizaje**")
            figure, axis = plt.subplots()
            history = st.session_state["cosine_mlp_history"]
            epochs = np.arange(1, len(history["loss"]) + 1)
            axis.plot(epochs, history["loss"], label="Entrenamiento", color="#33ff66")
            axis.plot(epochs, history["val_loss"], label="Validación", color="#ffb000")
            axis.set_xlabel("Época")
            axis.set_ylabel("MSE")
            axis.set_title("Pérdida durante el entrenamiento")
            axis.legend()
            axis.grid(True, alpha=0.3)
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

        with prediction_column:
            st.markdown("**Señal real y predicción de la red**")
            x = st.session_state["cosine_mlp_x"]
            y = st.session_state["cosine_mlp_y"]
            y_pred = st.session_state["cosine_mlp_predictions"].reshape(-1)
            order = np.argsort(x)
            figure, axis = plt.subplots()
            axis.plot(x[order], y[order], label="Coseno real")
            axis.plot(
                x[order],
                y_pred[order],
                label=f"Predicción {config['activation']}",
            )
            axis.set_xlabel("Tiempo (s)")
            axis.set_ylabel("Amplitud")
            axis.set_title("Ajuste de la señal coseno")
            axis.legend()
            axis.grid(True, alpha=0.3)
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

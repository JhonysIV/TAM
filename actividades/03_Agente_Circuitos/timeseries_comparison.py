"""Entrenamiento y visualización comparativa de modelos para series de tiempo."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

ARCHITECTURES = ("DNN", "SimpleRNN", "LSTM", "GRU", "Conv1D + LSTM")
SERIES_TYPES = ("Sintética (sensor)", "Coseno 2 Hz")
RESULTS_KEY = "timeseries_comparison_results_v2"
BASE_FREQUENCY = 2.0
BASE_SAMPLING_FREQUENCY = 10_000
SIGNAL_DURATION = 4
SUBSAMPLE_FACTOR = 20
AUTOREGRESSIVE_STEPS = 10


def sliding_windows(
    signal: np.ndarray,
    window_size: int,
    horizon: int,
    step: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crea pares entrada/futuro, avanzando cada ventana por un horizonte."""
    values = np.asarray(signal).reshape(-1)
    if window_size <= 0 or horizon <= 0:
        raise ValueError("La ventana y el horizonte deben ser mayores que cero.")
    step = horizon if step is None else step
    if step <= 0:
        raise ValueError("El paso de ventana debe ser mayor que cero.")

    starts = range(0, len(values) - window_size - horizon + 1, step)
    windows = list(starts)
    if not windows:
        raise ValueError("La señal no alcanza para formar una ventana y su horizonte.")

    x = np.stack([values[start : start + window_size] for start in windows])
    y = np.stack(
        [
            values[start + window_size : start + window_size + horizon]
            for start in windows
        ]
    )
    return x.astype(np.float32), y.astype(np.float32)


def generate_timeseries_series(
    series_type: str,
    subsampled: bool = False,
) -> dict[str, object]:
    """Genera la señal cosenoidal o la serie sintética del scratchpad."""
    if series_type == "Sintética (sensor)":
        sample_count = 40_000
        time = np.arange(sample_count)
        trend = 0.000025 * time
        slow_cycle = 0.6 * np.sin(2 * np.pi * time / 2400)
        fast_cycle = 0.15 * np.sin(2 * np.pi * time / 450)
        clean_signal = 20 + trend + slow_cycle + fast_cycle
        noise = 0.025 * np.random.RandomState(42).randn(sample_count)
        signal = (clean_signal + noise).astype(np.float32)
        train_limit = int(sample_count * 0.70)
        validation_limit = int(sample_count * 0.85)
        window_step = None
        normalize = True
        time_label = "Muestra"
    elif series_type == "Coseno 2 Hz":
        time = np.arange(0, SIGNAL_DURATION, 1 / BASE_SAMPLING_FREQUENCY)
        clean_signal = np.cos(2 * np.pi * BASE_FREQUENCY * time)
        signal = clean_signal.astype(np.float32)
        train_limit = int(len(signal) * 0.8)
        validation_limit = None
        window_step = None
        normalize = False
        time_label = "Tiempo (s)"
    else:
        raise ValueError(f"Serie no soportada: {series_type}")

    if subsampled:
        time = time[::SUBSAMPLE_FACTOR]
        signal = signal[::SUBSAMPLE_FACTOR]
        clean_signal = clean_signal[::SUBSAMPLE_FACTOR]
        sampling_frequency = BASE_SAMPLING_FREQUENCY // SUBSAMPLE_FACTOR
        window_size = 50
        horizon = 10
    else:
        sampling_frequency = BASE_SAMPLING_FREQUENCY
        window_size = 1000
        horizon = 200

    if series_type == "Sintética (sensor)":
        train_limit = int(len(signal) * 0.70)
        validation_limit = int(len(signal) * 0.85)
    else:
        train_limit = int(len(signal) * 0.8)

    return {
        "series_type": series_type,
        "time": np.asarray(time),
        "signal": np.asarray(signal, dtype=np.float32),
        "clean_signal": np.asarray(clean_signal, dtype=np.float32),
        "sampling_frequency": sampling_frequency,
        "window_size": window_size,
        "horizon": horizon,
        "train_limit": train_limit,
        "validation_limit": validation_limit,
        "normalize": normalize,
        "time_label": time_label,
        "window_step": window_step,
    }


def prepare_timeseries_data(
    subsampled: bool = False,
    series_type: str = "Sintética (sensor)",
    series_data: dict[str, object] | None = None,
) -> dict[str, object]:
    """Ventanea los segmentos cronológicos y prepara las entradas recurrentes."""
    generated = (
        series_data
        if series_data is not None
        else generate_timeseries_series(series_type, subsampled)
    )
    signal = generated["signal"]
    window_size = generated["window_size"]
    horizon = generated["horizon"]
    step = generated["window_step"] or horizon
    scale_mean = 0.0
    scale_std = 1.0

    if generated["series_type"] == "Sintética (sensor)":
        train_limit = generated["train_limit"]
        validation_limit = generated["validation_limit"]
        scale_mean = float(signal[:train_limit].mean())
        scale_std = float(signal[:train_limit].std())
        if scale_std == 0:
            raise ValueError("La desviación de la serie sintética no puede ser cero.")

        normalized_signal = (signal - scale_mean) / scale_std
        train_series = normalized_signal[:train_limit]
        validation_series = normalized_signal[train_limit:validation_limit]
        test_series = normalized_signal[validation_limit:]
        x_train, y_train = sliding_windows(train_series, window_size, horizon, step)
        x_validation, y_validation = sliding_windows(
            validation_series, window_size, horizon, step
        )
        x_test, y_test = sliding_windows(test_series, window_size, horizon, step)
        test_start = validation_limit
    else:
        train_limit = generated["train_limit"]
        normalized_signal = signal
        train_series = normalized_signal[:train_limit]
        test_series = normalized_signal[train_limit:]
        x_train, y_train = sliding_windows(
            train_series,
            window_size,
            horizon,
            step,
        )
        x_test, y_test = sliding_windows(test_series, window_size, horizon, step)
        x_validation = None
        y_validation = None
        validation_limit = None
        test_start = train_limit

    return {
        **generated,
        "x_train": x_train,
        "y_train": y_train,
        "x_validation": x_validation,
        "y_validation": y_validation,
        "x_test": x_test,
        "y_test": y_test,
        "x_train_rnn": x_train[..., np.newaxis],
        "x_validation_rnn": (
            x_validation[..., np.newaxis] if x_validation is not None else None
        ),
        "x_test_rnn": x_test[..., np.newaxis],
        "normalized_signal": normalized_signal,
        "test_series": test_series,
        "test_start": test_start,
        "scale_mean": scale_mean,
        "scale_std": scale_std,
        "window_step": step,
    }


def build_timeseries_model(
    architecture: str,
    window_size: int,
    horizon: int,
) -> tf.keras.Model:
    """Construye uno de los modelos disponibles para predecir el horizonte."""
    if architecture == "DNN":
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(window_size,)),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dense(horizon),
            ]
        )
    else:
        layers: list[tf.keras.layers.Layer] = [
            tf.keras.layers.Input(shape=(window_size, 1))
        ]
        if architecture == "SimpleRNN":
            layers.extend([tf.keras.layers.SimpleRNN(64), tf.keras.layers.Dense(horizon)])
        elif architecture == "LSTM":
            layers.extend([tf.keras.layers.LSTM(64), tf.keras.layers.Dense(horizon)])
        elif architecture == "GRU":
            layers.extend([tf.keras.layers.GRU(64), tf.keras.layers.Dense(horizon)])
        elif architecture == "Conv1D + LSTM":
            layers.extend(
                [
                    tf.keras.layers.Conv1D(
                        16,
                        kernel_size=10,
                        strides=5,
                        activation="tanh",
                    ),
                    tf.keras.layers.LSTM(32),
                    tf.keras.layers.Dense(horizon),
                ]
            )
        else:
            raise ValueError(f"Arquitectura no soportada: {architecture}")
        model = tf.keras.Sequential(layers)

    model.compile(optimizer="adam", loss="mse")
    return model


def _format_model_input(architecture: str, features: np.ndarray) -> np.ndarray:
    """Selecciona la forma de entrada requerida por la arquitectura."""
    if architecture == "DNN":
        return features
    return features[..., np.newaxis]


def _model_input(architecture: str, data: dict[str, object], split: str) -> np.ndarray:
    """Obtiene el conjunto pedido con la forma de entrada de la arquitectura."""
    return _format_model_input(architecture, data[f"x_{split}"])


def _mse(model: tf.keras.Model, x: np.ndarray, y: np.ndarray) -> float:
    """Evalúa MSE sin imprimir progreso por lote."""
    return float(model.evaluate(x, y, verbose=0))


def _to_original_scale(results: dict[str, object], values: np.ndarray) -> np.ndarray:
    """Desnormaliza una señal con estadísticas calculadas sólo sobre entrenamiento."""
    return values * results["scale_std"] + results["scale_mean"]


def _train_model(
    architecture: str,
    data: dict[str, object],
    epochs: int,
    batch_size: int,
) -> dict[str, object]:
    """Entrena un modelo con validación cronológica y control del sobreajuste."""
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_validation = data["x_validation"]
    y_validation = data["y_validation"]
    if x_validation is None:
        validation_size = max(1, int(len(x_train) * 0.2))
        fit_end = len(x_train) - validation_size
        x_fit, y_fit = x_train[:fit_end], y_train[:fit_end]
        x_validation, y_validation = x_train[fit_end:], y_train[fit_end:]
    else:
        x_fit, y_fit = x_train, y_train

    tf.keras.utils.set_random_seed(42)
    model = build_timeseries_model(
        architecture,
        window_size=data["window_size"],
        horizon=data["horizon"],
    )

    start = perf_counter()
    history = model.fit(
        _format_model_input(architecture, x_fit),
        y_fit,
        validation_data=(
            _format_model_input(architecture, x_validation),
            y_validation,
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=7,
                min_lr=1e-5,
            ),
        ],
        shuffle=True,
        verbose=0,
    )
    training_seconds = perf_counter() - start

    x_validation_model = (
        _format_model_input(architecture, x_validation)
    )
    x_train_model = _model_input(architecture, data, "train")
    x_test_model = _model_input(architecture, data, "test")

    return {
        "model": model,
        "history": history.history,
        "training_seconds": training_seconds,
        "mse_train": _mse(model, x_train_model, y_train),
        "mse_validation": _mse(model, x_validation_model, y_validation),
        "mse_test": _mse(model, x_test_model, data["y_test"]),
    }


def _render_series_overview(series_data: dict[str, object]) -> None:
    """Muestra la serie sintética completa y los límites temporales de sus conjuntos."""
    time = series_data["time"]
    signal = series_data["signal"]
    clean_signal = series_data["clean_signal"]
    stride = max(1, len(signal) // 5000)
    train_limit = series_data["train_limit"]
    validation_limit = series_data["validation_limit"]

    figure, axis = plt.subplots(figsize=(12, 4))
    if validation_limit is None:
        segments = [
            (0, train_limit, "Entrenamiento"),
            (train_limit, len(signal), "Prueba"),
        ]
    else:
        segments = [
            (0, train_limit, "Entrenamiento"),
            (train_limit, validation_limit, "Validación"),
            (validation_limit, len(signal), "Prueba"),
        ]

    for start, end, label in segments:
        axis.plot(
            time[start:end:stride],
            signal[start:end:stride],
            label=label,
            linewidth=0.9,
        )
        if start:
            axis.axvline(time[start], color="black", linestyle=":", alpha=0.6)

    if series_data["series_type"] == "Sintética (sensor)":
        axis.plot(
            time[::stride],
            clean_signal[::stride],
            color="black",
            linewidth=1.2,
            alpha=0.8,
            label="Tendencia y ciclos sin ruido",
        )
    axis.set_title(f"Serie temporal: {series_data['series_type']}")
    axis.set_xlabel(series_data["time_label"])
    axis.set_ylabel("Valor")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

    if series_data["series_type"] == "Sintética (sensor)":
        st.caption(
            "La serie incluye ruido aleatorio. Ese ruido futuro no se puede anticipar "
            "muestra a muestra; el pronóstico estima principalmente la tendencia y los ciclos."
        )


def _render_learning_curves(results: dict[str, object]) -> None:
    """Grafica las pérdidas de entrenamiento y validación de los modelos."""
    figure, axis = plt.subplots(figsize=(11, 4.5))
    for architecture, history in results["histories"].items():
        epochs = np.arange(1, len(history["loss"]) + 1)
        axis.plot(epochs, history["loss"], label=f"{architecture} train")
        axis.plot(
            epochs,
            history["val_loss"],
            linestyle="--",
            label=f"{architecture} val",
        )
    axis.set_xlabel("Época")
    axis.set_ylabel("MSE")
    axis.set_title("Curvas de aprendizaje")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def _render_prediction(results: dict[str, object]) -> None:
    """Compara la ventana elegida con el horizonte real y las predicciones."""
    x_test = results["x_test"]
    y_test = results["y_test"]
    horizon = results["horizon"]
    window_size = results["window_size"]
    max_index = len(x_test) - 1
    index_key = "timeseries_test_window_index"
    if st.session_state.get(index_key, 0) > max_index:
        st.session_state[index_key] = max_index
    index = st.slider(
        "Índice de ventana de prueba",
        min_value=0,
        max_value=max_index,
        value=0,
        key=index_key,
    )

    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(
        np.arange(window_size),
        _to_original_scale(results, x_test[index]),
        label="Ventana de entrada",
    )
    future_indices = np.arange(window_size, window_size + horizon)
    axis.plot(
        future_indices,
        _to_original_scale(results, y_test[index]),
        color="black",
        linestyle=":",
        linewidth=2,
        label=(
            "Real futura (con ruido)"
            if results["series_type"] == "Sintética (sensor)"
            else "Señal real futura"
        ),
    )
    if results["series_type"] == "Sintética (sensor)":
        test_clean_signal = results["clean_signal"][results["test_start"] :]
        clean_start = index * results["window_step"] + window_size
        clean_future = test_clean_signal[clean_start : clean_start + horizon]
        axis.plot(
            future_indices[: len(clean_future)],
            clean_future,
            color="gray",
            linestyle="--",
            label="Tendencia y ciclos",
        )

    for architecture, model in results["models"].items():
        model_input = (
            x_test[index : index + 1]
            if architecture == "DNN"
            else results["x_test_rnn"][index : index + 1]
        )
        prediction = model.predict(model_input, verbose=0).reshape(-1)
        axis.plot(
            future_indices,
            _to_original_scale(results, prediction),
            label=f"Predicción {architecture}",
        )

    axis.set_xlabel("Muestra dentro de la ventana")
    axis.set_ylabel("Amplitud")
    axis.set_title(f"Pronóstico para ventana de prueba {index}")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def _render_autoregressive_forecast(results: dict[str, object]) -> None:
    """Grafica diez horizontes recursivos al final del conjunto de prueba."""
    window_size = results["window_size"]
    horizon = results["horizon"]
    test_series = results["test_series"]
    step_count = min(
        AUTOREGRESSIVE_STEPS,
        max(0, (len(test_series) - window_size) // horizon),
    )
    if step_count == 0:
        st.info("El segmento de prueba es demasiado corto para el pronóstico extendido.")
        return

    forecast_length = step_count * horizon
    context_start = len(test_series) - window_size - forecast_length
    initial_window = test_series[context_start : context_start + window_size]
    normalized_future = test_series[context_start + window_size :]
    future_indices = np.arange(window_size, window_size + len(normalized_future))
    test_start = results["test_start"]
    absolute_future_start = test_start + context_start + window_size

    figure, axis = plt.subplots(figsize=(12, 4.5))
    axis.plot(
        np.arange(window_size),
        _to_original_scale(results, initial_window),
        label="Ventana de entrada",
    )
    axis.plot(
        future_indices,
        _to_original_scale(results, normalized_future),
        color="black",
        linewidth=1,
        alpha=0.65,
        label="Prueba real (incluye ruido)",
    )
    if results["series_type"] == "Sintética (sensor)":
        clean_future = results["clean_signal"][
            absolute_future_start : absolute_future_start + forecast_length
        ]
        axis.plot(
            future_indices[: len(clean_future)],
            clean_future,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            label="Tendencia y ciclos sin ruido",
        )

    for architecture, model in results["models"].items():
        window = initial_window.copy()
        forecast_parts = []
        for _ in range(step_count):
            model_features = _format_model_input(
                architecture,
                window[np.newaxis, :],
            )
            prediction = np.asarray(model(model_features, training=False))[0]
            forecast_parts.append(prediction)
            window = np.concatenate((window[horizon:], prediction))

        forecast = np.concatenate(forecast_parts)[:forecast_length]
        axis.plot(
            future_indices[: len(forecast)],
            _to_original_scale(results, forecast),
            label=f"Pronóstico recursivo {architecture}",
        )

    axis.axvline(window_size, color="black", linestyle=":", alpha=0.7)
    axis.set_xlabel("Muestras desde el inicio del pronóstico")
    axis.set_ylabel("Valor")
    axis.set_title(f"Pronóstico extendido al final de prueba ({forecast_length} muestras)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def render_timeseries_comparison_tab(tab) -> None:
    """Presenta los controles, el entrenamiento y la comparación DNN/RNN."""
    with tab:
        st.subheader("Series de Tiempo")
        st.markdown(
            """
### ¿Qué significa pronosticar una serie?

El modelo recibe una **ventana de valores pasados** y predice el siguiente horizonte.
La DNN ve la ventana como un vector; el LSTM procesa sus valores en orden temporal.
Entrenamiento, validación y prueba respetan el orden del tiempo para evaluar datos
posteriores, no puntos mezclados al azar.

En la serie sintética hay ruido aleatorio: se pueden aprender la tendencia y los ciclos,
pero no anticipar exactamente cada fluctuación futura.
"""
        )
        st.write(
            "Compara pronósticos de una serie sintética con tendencia, ciclos y ruido "
            "o de una señal cosenoidal de 2 Hz."
        )

        with st.expander("Configuración del experimento", expanded=True):
            series_type = st.selectbox(
                "Serie temporal",
                options=SERIES_TYPES,
                index=0,
                key="timeseries_comparison_series_type",
            )
            selected_architectures = st.multiselect(
                "Arquitecturas a entrenar",
                options=ARCHITECTURES,
                default=["DNN", "LSTM"],
                key="timeseries_comparison_architectures",
            )
            subsampled = st.checkbox(
                "Submuestrear señal (1:20, fs=500 Hz)",
                value=False,
                key="timeseries_comparison_subsampled",
            )
            epochs_column, batch_column = st.columns(2)
            with epochs_column:
                epochs = st.slider(
                    "Épocas por modelo",
                    min_value=1,
                    max_value=200,
                    value=20,
                    key="timeseries_comparison_epochs",
                )
            with batch_column:
                batch_size = st.slider(
                    "Batch size",
                    min_value=1,
                    max_value=128,
                    value=16,
                    key="timeseries_comparison_batch_size",
                )
            train_button = st.button(
                "Entrenar y Evaluar Modelos",
                type="primary",
                key="train_timeseries_comparison",
            )

        series_data = generate_timeseries_series(series_type, subsampled)
        st.markdown("**Serie temporal generada**")
        _render_series_overview(series_data)

        if train_button:
            if not selected_architectures:
                st.error("Selecciona al menos una arquitectura para entrenar.")
            else:
                data = prepare_timeseries_data(
                    subsampled,
                    series_type=series_type,
                    series_data=series_data,
                )
                trained_models: dict[str, tf.keras.Model] = {}
                histories: dict[str, dict[str, list[float]]] = {}
                metrics: dict[str, dict[str, float]] = {}
                training_times: dict[str, float] = {}

                tf.keras.backend.clear_session()
                for position, architecture in enumerate(selected_architectures, start=1):
                    with st.spinner(
                        f"Entrenando {architecture} ({position}/{len(selected_architectures)})..."
                    ):
                        training = _train_model(architecture, data, epochs, batch_size)
                    trained_models[architecture] = training["model"]
                    histories[architecture] = training["history"]
                    training_times[architecture] = training["training_seconds"]
                    metrics[architecture] = {
                        "MSE Entrenamiento": training["mse_train"],
                        "MSE Validación": training["mse_validation"],
                        "MSE Test": training["mse_test"],
                    }

                st.session_state[RESULTS_KEY] = {
                    "models": trained_models,
                    "histories": histories,
                    "metrics": metrics,
                    "training_times": training_times,
                    "x_train": data["x_train"],
                    "y_train": data["y_train"],
                    "x_test": data["x_test"],
                    "y_test": data["y_test"],
                    "x_train_rnn": data["x_train_rnn"],
                    "x_validation_rnn": data["x_validation_rnn"],
                    "x_test_rnn": data["x_test_rnn"],
                    "series_type": data["series_type"],
                    "time": data["time"],
                    "signal": data["signal"],
                    "clean_signal": data["clean_signal"],
                    "normalized_signal": data["normalized_signal"],
                    "test_series": data["test_series"],
                    "test_start": data["test_start"],
                    "train_limit": data["train_limit"],
                    "validation_limit": data["validation_limit"],
                    "scale_mean": data["scale_mean"],
                    "scale_std": data["scale_std"],
                    "time_label": data["time_label"],
                    "window_step": data["window_step"],
                    "window_size": data["window_size"],
                    "horizon": data["horizon"],
                    "sampling_frequency": data["sampling_frequency"],
                    "settings": {
                        "architectures": list(selected_architectures),
                        "series_type": series_type,
                        "subsampled": subsampled,
                        "epochs": epochs,
                        "batch_size": batch_size,
                    },
                }

        results = st.session_state.get(RESULTS_KEY)
        if results is None:
            st.info("Configura el experimento y entrena los modelos para ver la comparación.")
            return

        settings = results["settings"]
        st.caption(
            f"Último entrenamiento: {settings['series_type']}, "
            f"fs={results['sampling_frequency']} Hz, "
            f"ventana={results['window_size']}, horizonte={results['horizon']}, "
            f"épocas={settings['epochs']}, batch_size={settings['batch_size']}. "
            "Los resultados se conservan al ajustar la visualización; vuelve a pulsar "
            "«Entrenar y Evaluar Modelos» para aplicar cambios de configuración."
        )
        if results["series_type"] == "Sintética (sensor)":
            st.caption(
                "MSE calculado sobre la señal normalizada con media y desviación "
                "estándar del tramo de entrenamiento."
            )

        metric_rows = [
            {
                "Modelo": architecture,
                **results["metrics"][architecture],
                "Tiempo (s)": results["training_times"][architecture],
            }
            for architecture in results["models"]
        ]
        metric_frame = pd.DataFrame(metric_rows).sort_values(
            "MSE Test",
            ascending=True,
        )
        st.dataframe(metric_frame, hide_index=True, width="stretch")

        st.markdown("**Curvas de aprendizaje**")
        _render_learning_curves(results)

        st.markdown("**Predicción sobre una ventana de prueba**")
        _render_prediction(results)
        st.markdown("**Pronóstico extendido al final del conjunto de prueba**")
        _render_autoregressive_forecast(results)

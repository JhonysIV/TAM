from pathlib import Path
import sys

import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from timeseries_comparison import (
    ARCHITECTURES,
    RESULTS_KEY,
    build_timeseries_model,
    generate_timeseries_series,
    prepare_timeseries_data,
    sliding_windows,
)

APP_FILE = str(PROJECT_DIR / "app.py")


def test_windowed_data_has_expected_shapes_and_chronological_split():
    raw_synthetic = generate_timeseries_series("Sintética (sensor)")
    sample_indexes = raw_synthetic["time"]
    expected_clean = (
        20
        + 0.000025 * sample_indexes
        + 0.6 * np.sin(2 * np.pi * sample_indexes / 2400)
        + 0.15 * np.sin(2 * np.pi * sample_indexes / 450)
    )
    assert len(raw_synthetic["signal"]) == 40_000
    assert raw_synthetic["train_limit"] == 28_000
    assert raw_synthetic["validation_limit"] == 34_000
    np.testing.assert_allclose(raw_synthetic["clean_signal"], expected_clean, rtol=1e-6)
    np.testing.assert_allclose(
        raw_synthetic["signal"] - raw_synthetic["clean_signal"],
        0.025 * np.random.RandomState(42).randn(40_000),
        atol=2e-6,
    )

    synthetic = prepare_timeseries_data(series_type="Sintética (sensor)")
    assert len(synthetic["signal"]) == 40_000
    assert synthetic["sampling_frequency"] == 10_000
    assert synthetic["x_train"].shape == (135, 1000)
    assert synthetic["y_train"].shape == (135, 200)
    assert synthetic["x_validation"].shape == (25, 1000)
    assert synthetic["x_test"].shape == (25, 1000)
    assert synthetic["y_test"].shape == (25, 200)
    assert synthetic["x_train_rnn"].shape == (135, 1000, 1)
    assert synthetic["x_test_rnn"].shape == (25, 1000, 1)
    assert abs(float(synthetic["normalized_signal"][:28_000].mean())) < 3e-6

    subsampled = prepare_timeseries_data(
        subsampled=True,
        series_type="Sintética (sensor)",
    )
    assert subsampled["sampling_frequency"] == 500
    assert subsampled["x_train"].shape == (135, 50)
    assert subsampled["x_validation"].shape == (25, 50)
    assert subsampled["y_train"].shape == (135, 10)
    assert subsampled["x_test_rnn"].shape == (25, 50, 1)

    windows, targets = sliding_windows(np.arange(20), window_size=6, horizon=3)
    assert windows.shape == (4, 6)
    assert targets.shape == (4, 3)
    np.testing.assert_array_equal(windows[1], np.arange(3, 9))
    np.testing.assert_array_equal(targets[1], np.arange(9, 12))

    cosine = prepare_timeseries_data(series_type="Coseno 2 Hz")
    assert cosine["x_train"].shape == (155, 1000)
    assert cosine["x_test"].shape == (35, 1000)
    assert cosine["x_validation"] is None


def test_every_architecture_outputs_the_requested_forecast_horizon():
    for architecture in ARCHITECTURES:
        model = build_timeseries_model(architecture, window_size=50, horizon=10)
        assert model.output_shape == (None, 10)
        if architecture == "Conv1D + LSTM":
            convolution = next(
                layer for layer in model.layers if layer.__class__.__name__ == "Conv1D"
            )
            assert convolution.filters == 16
            assert convolution.kernel_size == (10,)
            assert convolution.strides == (5,)
            assert convolution.activation.__name__ == "tanh"


def test_comparison_tab_trains_selected_model_and_retains_test_results():
    app = AppTest.from_file(APP_FILE, default_timeout=240).run()

    assert not app.exception
    assert "📊 Series de Tiempo" in [
        tab.label for tab in app.tabs
    ]
    assert any("ventana de valores pasados" in block.value for block in app.markdown)
    assert "INDEXAR DOCUMENTO BASE" in [button.label for button in app.button]

    architectures = next(
        widget for widget in app.multiselect if widget.label == "Arquitecturas a entrenar"
    )
    architectures.set_value(list(ARCHITECTURES))
    subsampling = next(
        widget for widget in app.checkbox if widget.label == "Submuestrear señal (1:20, fs=500 Hz)"
    )
    subsampling.set_value(True)
    epochs = next(widget for widget in app.slider if widget.label == "Épocas por modelo")
    epochs.set_value(1)
    train_button = next(
        widget for widget in app.button if widget.label == "Entrenar y Evaluar Modelos"
    )
    train_button.click()
    app.run()

    assert not app.exception
    results = app.session_state[RESULTS_KEY]
    assert list(results["models"]) == list(ARCHITECTURES)
    assert results["x_test"].shape == (25, 50)
    assert results["y_test"].shape == (25, 10)
    assert results["x_test_rnn"].shape == (25, 50, 1)
    for architecture in ARCHITECTURES:
        assert len(results["histories"][architecture]["loss"]) == 1
        assert len(results["histories"][architecture]["val_loss"]) == 1
        assert np.isfinite(results["metrics"][architecture]["MSE Test"])

    metrics_before = results["metrics"]
    times_before = results["training_times"]
    test_window = next(
        widget for widget in app.slider if widget.label == "Índice de ventana de prueba"
    )
    test_window.set_value(1)
    app.run()

    assert not app.exception
    retained = app.session_state[RESULTS_KEY]
    assert retained["metrics"] == metrics_before
    assert retained["training_times"] == times_before

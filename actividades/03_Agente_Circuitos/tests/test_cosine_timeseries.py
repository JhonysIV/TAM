from pathlib import Path
import sys

import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from cosine_timeseries import build_cosine_model

APP_FILE = str(PROJECT_DIR / "app.py")


def test_default_model_matches_the_selu_scratchpad_architecture():
    model = build_cosine_model(
        hidden_layers=4,
        neurons=64,
        final_neurons=32,
        activation="selu",
    )

    assert [layer.units for layer in model.layers] == [64, 64, 64, 32, 1]
    assert [layer.activation.__name__ for layer in model.layers[:-1]] == ["selu"] * 4
    assert model.layers[-1].activation.__name__ == "linear"
    assert np.isclose(float(model.optimizer.learning_rate.numpy()), 0.001)


def test_cosine_tab_allows_configuration_and_keeps_results_across_reruns():
    app = AppTest.from_file(APP_FILE, default_timeout=240).run()

    assert not app.exception
    assert "Ajuste del coseno" in [tab.label for tab in app.tabs]
    assert "📈 Regresión" in [tab.label for tab in app.tabs]
    assert "⚖️ Comparación" not in [tab.label for tab in app.tabs]
    assert "regresión e interpolación" in " ".join(
        block.value for block in app.markdown
    )
    cosine_controls = {
        slider.label: slider.value
        for slider in app.slider
        if slider.label
        in {
            "Frecuencia base f (Hz)",
            "Épocas",
            "Capas ocultas Dense",
            "Neuronas en las capas anteriores a la última",
            "Neuronas en la última capa oculta",
        }
    }
    assert cosine_controls == {
        "Frecuencia base f (Hz)": 2.0,
        "Épocas": 200,
        "Capas ocultas Dense": 4,
        "Neuronas en las capas anteriores a la última": 64,
        "Neuronas en la última capa oculta": 32,
    }

    next(slider for slider in app.slider if slider.label == "Épocas" and slider.value == 200).set_value(1)
    next(slider for slider in app.slider if slider.label == "Capas ocultas Dense").set_value(2)
    next(
        slider
        for slider in app.slider
        if slider.label == "Neuronas en las capas anteriores a la última"
    ).set_value(16)
    next(
        slider
        for slider in app.slider
        if slider.label == "Neuronas en la última capa oculta"
    ).set_value(8)
    activation = next(
        selectbox for selectbox in app.selectbox if selectbox.label == "Función de activación"
    )
    activation.set_value("relu")
    app.button[0].click()
    app.run()

    assert not app.exception
    model = app.session_state["cosine_mlp_model"]
    assert model.input_shape == (None, 1)
    assert [layer.units for layer in model.layers] == [16, 8, 1]
    assert [layer.activation.__name__ for layer in model.layers[:-1]] == ["relu"] * 2
    assert model.layers[-1].activation.__name__ == "linear"
    assert len(app.session_state["cosine_mlp_history"]["loss"]) == 1
    assert len(app.session_state["cosine_mlp_history"]["val_loss"]) == 1
    assert app.session_state["cosine_mlp_X_test"].shape == (800, 1)
    assert np.max(np.abs(app.session_state["cosine_mlp_X_test"])) < 2.0
    assert app.session_state["cosine_mlp_x"][0] == -2.0
    assert app.session_state["cosine_mlp_y_test"].shape == (800,)
    assert app.session_state["cosine_mlp_predictions"].shape == (4000, 1)
    assert np.isfinite(app.session_state["cosine_mlp_mse"])

    mse = app.session_state["cosine_mlp_mse"]
    next(slider for slider in app.slider if slider.label == "Frecuencia base f (Hz)").set_value(2.5)
    app.run()

    assert not app.exception
    assert app.session_state["cosine_mlp_mse"] == mse
    assert "MSE final en prueba" in [metric.label for metric in app.metric]

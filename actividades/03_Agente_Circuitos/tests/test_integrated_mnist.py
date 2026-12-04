"""Prueba las vistas MNIST dentro de la app completa, sin Ollama ni navegador."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
MNIST_DIRECTORY = PROJECT_DIRECTORY / "mnist"
for import_path in (PROJECT_DIRECTORY, MNIST_DIRECTORY):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from tam_mnist.comparacion import (
    NOMBRE_CONVOLUCIONAL,
    NOMBRE_DENSA,
    build_conv_network,
    build_dense_network,
    save_network,
)
from tam_mnist.modelo import build_model, save_artifact

APP_FILE = str(PROJECT_DIRECTORY / "app.py")


def test_integrated_app_shows_the_class_network_explanations(tmp_path, monkeypatch):
    monkeypatch.setenv("TAM_MNIST_MODEL_DIR", str(tmp_path))
    save_artifact(build_model(), {"test_accuracy": 0.96, "epochs": 5}, tmp_path)
    save_network(NOMBRE_DENSA, build_dense_network(), {}, tmp_path)
    save_network(NOMBRE_CONVOLUCIONAL, build_conv_network(), {}, tmp_path)

    class StubVectorstore:
        pass

    monkeypatch.setattr("agent_backend.open_vectorstore", lambda: StubVectorstore())
    monkeypatch.setattr("agent_backend.indexed_filenames", lambda _: [])
    app = AppTest.from_file(APP_FILE, default_timeout=180).run()

    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert "🔵 Red densa" in labels
    assert "🟣 Convolucional" in labels
    assert "📈 Regresión" in labels
    assert "📊 Series de Tiempo" in labels
    assert "▣ Agente" in labels

    markdown = " ".join(block.value for block in app.markdown)
    subheaders = " ".join(block.value for block in app.subheader)
    assert "Qué hace una red densa, en una cuenta" in markdown
    assert "Qué hace un filtro, en una cuenta" in markdown
    assert "Las dos redes sobre la misma entrada" in subheaders
    assert "Red densa 64-16 del cuaderno" in subheaders

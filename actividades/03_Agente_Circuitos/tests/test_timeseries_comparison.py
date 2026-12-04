"""Tests de la pestaña de series basada en la receta del cuaderno."""

from pathlib import Path
import sys

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "mnist"))

from series import backend

APP_FILE = str(PROJECT_DIR / "app.py")


def test_serie_sintetica_y_corte_cronologico():
    serie = backend.serie_sintetica(1000)
    otra = backend.serie_sintetica(1000)
    particion = backend.dividir(serie)

    assert np.allclose(serie, otra)
    assert len(particion.entrenamiento) == 700
    assert len(particion.validacion) == 150
    assert len(particion.prueba) == 150
    assert particion.media == pytest.approx(float(serie[:700].mean()))
    assert particion.desvio == pytest.approx(float(serie[:700].std()))


def test_ventanas_no_contienen_el_futuro():
    senal = np.arange(50, dtype=np.float32)
    ventanas, objetivos = backend.crear_ventanas(senal, 10, 5, 5)

    assert ventanas.shape == (8, 10)
    assert objetivos.shape == (8, 5)
    np.testing.assert_array_equal(ventanas[1], senal[5:15])
    np.testing.assert_array_equal(objetivos[1], senal[15:20])


def test_cuatro_arquitecturas_tienen_mismo_horizonte():
    for nombre in backend.NOMBRES:
        modelo = backend.construir_modelo(nombre, 30, 7, unidades=8)
        entrada = np.zeros((3, 30)) if nombre == "DNN" else np.zeros((3, 30, 1))
        assert modelo.predict(entrada, verbose=0).shape == (3, 7)


def test_pestana_presenta_receta_cronologica():
    app = AppTest.from_file(APP_FILE, default_timeout=300).run()

    assert not app.exception
    etiquetas = " ".join(block.value for block in app.markdown)
    assert "Pronosticar es mirar el pasado" in etiquetas
    assert "70% entrenamiento" in etiquetas
    assert "DNN" in etiquetas

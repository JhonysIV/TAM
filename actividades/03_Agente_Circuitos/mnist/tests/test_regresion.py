from pathlib import Path
import sys

import numpy as np
import pytest

MNIST_DIR = Path(__file__).resolve().parents[1]
if str(MNIST_DIR) not in sys.path:
    sys.path.insert(0, str(MNIST_DIR))

from regresion import backend


def test_ajuste_cerrado_recupera_la_recta_sin_ruido():
    x, y = backend.datos_lineales(pendiente=3.0, ordenada=1.0, ruido=0.0, puntos=101)

    coeficientes = backend.ajuste_cerrado(x, y)

    assert coeficientes.pendiente == pytest.approx(3.0, abs=1e-8)
    assert coeficientes.ordenada == pytest.approx(1.0, abs=1e-8)


def test_mse_se_acerca_al_piso_teorico_del_ruido():
    x, y = backend.datos_lineales(ruido=2.0, puntos=2000)

    error = backend.metricas(y, backend.predecir(backend.ajuste_cerrado(x, y), x))

    assert error["mse"] == pytest.approx(4.0, rel=0.15)


def test_ridge_encoge_la_pendiente_sin_penalizar_la_ordenada():
    x, y = backend.datos_lineales(ruido=2.0)

    libre = backend.ajuste_cerrado(x, y)
    encogida = backend.ajuste_ridge(x, y, lam=500.0)

    assert abs(encogida.pendiente) < abs(libre.pendiente)
    assert encogida.ordenada == pytest.approx(libre.ordenada, abs=1e-6)


def test_penalizacion_negativa_no_es_valida():
    x, y = backend.datos_lineales()

    with pytest.raises(ValueError):
        backend.ajuste_ridge(x, y, lam=-1.0)


def test_metricas_calculan_mse_mae_y_r2():
    y = np.array([1.0, 2.0, 3.0])
    prediccion = np.array([1.0, 2.0, 5.0])

    error = backend.metricas(y, prediccion)

    assert error["mse"] == pytest.approx(4.0 / 3.0)
    assert error["mae"] == pytest.approx(2.0 / 3.0)
    assert error["r2"] == pytest.approx(-1.0)


def test_particion_separa_entrenamiento_y_prueba_sin_traslape():
    entrenamiento, prueba = backend.particion(100, semilla=42)

    assert len(set(entrenamiento) & set(prueba)) == 0
    assert sorted(np.concatenate([entrenamiento, prueba]).tolist()) == list(range(100))
    assert len(prueba) == 20

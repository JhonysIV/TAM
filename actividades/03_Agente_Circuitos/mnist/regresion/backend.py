"""Regresión lineal: datos con ruido, estimadores y métricas.

Replica el experimento de `experimentos/scratchpad_4.ipynb` (celdas 16-19) pero con las
piezas que al cuaderno le faltan: ruido, solución cerrada de referencia, regularización y
métricas. El cuaderno ajusta una recta **exacta** con `Dense(1)` y `mse`; acá la recta
tiene ruido, así que el ajuste tiene algo que aprender y se puede comparar contra el piso
teórico del error.

Decisiones y por qué:

* `Dense(1)` sin activación **es** una regresión lineal: la red y la fórmula cerrada buscan
  el mismo objetivo. Tener las dos permite verificar que el descenso de gradiente llegó al
  mismo lugar.
* Ridge no penaliza la ordenada: el término `λ` se aplica solo a la pendiente, porque
  encoger el intercepto desplaza la recta sin reducir varianza.
* El MSE mínimo posible es la varianza del ruido. Si el error de prueba queda por debajo,
  hay fuga de datos o suerte, no pericia.
"""

from dataclasses import dataclass

import numpy as np

RANGO_X = (-10.0, 10.0)
SEMILLA = 42


@dataclass(frozen=True)
class Coeficientes:
    """Parámetros de la recta ajustada."""

    pendiente: float
    ordenada: float


def datos_lineales(
    pendiente: float = 3.0,
    ordenada: float = 1.0,
    ruido: float = 2.0,
    puntos: int = 200,
    semilla: int = SEMILLA,
    rango: tuple[float, float] = RANGO_X,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera `y = pendiente · x + ordenada + ruido gaussiano`, reproducible por semilla."""
    generador = np.random.default_rng(semilla)
    x = np.linspace(rango[0], rango[1], puntos)
    y = pendiente * x + ordenada
    if ruido > 0.0:
        y = y + generador.normal(0.0, ruido, puntos)
    return x, y


def diseno(x: np.ndarray) -> np.ndarray:
    """Matriz de diseño `[x, 1]`: una columna por parámetro a estimar."""
    x = np.asarray(x, dtype=np.float64).ravel()
    return np.column_stack([x, np.ones_like(x)])


def particion(
    cantidad: int,
    semilla: int = SEMILLA,
    fraccion_prueba: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Índices de entrenamiento y de prueba, mezclados con semilla fija.

    Los puntos de una regresión son independientes, así que mezclarlos no filtra información
    (en una serie de tiempo sí, y por eso allí el corte es por tiempo). Lo que importa es el
    orden: el estimador se ajusta **solo** con entrenamiento y se evalúa con prueba. Si ve los
    puntos de prueba, el error que se informa es en-muestra y puede quedar por debajo del piso
    `σ²`, que es justo lo que la pestaña advierte como señal de fuga.
    """
    generador = np.random.default_rng(semilla)
    orden = generador.permutation(int(cantidad))
    corte = min(max(1, int(round(cantidad * fraccion_prueba))), cantidad - 1)
    return np.sort(orden[corte:]), np.sort(orden[:corte])


def ajuste_cerrado(x: np.ndarray, y: np.ndarray) -> Coeficientes:
    """Solución de mínimos cuadrados en forma cerrada: `w = (XᵀX)⁻¹Xᵀy`."""
    w = np.linalg.lstsq(diseno(x), np.asarray(y, dtype=np.float64).ravel(), rcond=None)[0]
    return Coeficientes(pendiente=float(w[0]), ordenada=float(w[1]))


def ajuste_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> Coeficientes:
    """Solución cerrada con penalización `λ` sobre la pendiente: `(XᵀX + λI)⁻¹Xᵀy`."""
    if lam < 0.0:
        raise ValueError("La penalización λ no puede ser negativa.")
    A = diseno(x)
    penalizacion = np.diag([float(lam), 0.0])
    w = np.linalg.solve(A.T @ A + penalizacion, A.T @ np.asarray(y, dtype=np.float64).ravel())
    return Coeficientes(pendiente=float(w[0]), ordenada=float(w[1]))


def predecir(coeficientes: Coeficientes, x: np.ndarray) -> np.ndarray:
    """Aplica la recta a un vector de entradas."""
    return coeficientes.pendiente * np.asarray(x, dtype=np.float64).ravel() + coeficientes.ordenada


def metricas(y: np.ndarray, prediccion: np.ndarray) -> dict[str, float]:
    """Error cuadrático medio, error absoluto medio y coeficiente de determinación."""
    real = np.asarray(y, dtype=np.float64).ravel()
    estimado = np.asarray(prediccion, dtype=np.float64).ravel()
    error = real - estimado
    varianza_total = float(np.sum((real - real.mean()) ** 2))
    return {
        "mse": float(np.mean(error**2)),
        "mae": float(np.mean(np.abs(error))),
        "r2": 1.0 - float(np.sum(error**2)) / varianza_total if varianza_total > 0.0 else 0.0,
    }


def entrenar_densa(
    x: np.ndarray,
    y: np.ndarray,
    epocas: int = 100,
    semilla: int = SEMILLA,
) -> Coeficientes:
    """Ajusta la misma recta por descenso de gradiente: `Dense(1)` con pérdida `mse`.

    Es la vía del cuaderno. Devuelve los coeficientes ya entrenados, para compararlos con
    la solución cerrada y verificar que el optimizador llegó al mismo lugar.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(semilla)
    modelo = tf.keras.Sequential(
        [tf.keras.layers.Input(shape=(1,)), tf.keras.layers.Dense(1)]
    )
    modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])
    modelo.fit(
        np.asarray(x, dtype=np.float32).reshape(-1, 1),
        np.asarray(y, dtype=np.float32),
        epochs=int(epocas),
        batch_size=32,
        verbose=0,
    )
    capa = modelo.layers[0]
    pendiente, ordenada = capa.get_weights()
    return Coeficientes(pendiente=float(pendiente[0][0]), ordenada=float(ordenada[0]))

"""Series de tiempo con ventanas deslizantes y corte cronológico."""

from dataclasses import dataclass

import numpy as np

SEMILLA = 42
BASE = 20.0
TENDENCIA = 0.000025
AMPLITUD_LENTA = 0.6
PERIODO_LENTO = 2400.0
AMPLITUD_RAPIDA = 0.15
PERIODO_RAPIDO = 450.0
RUIDO = 0.025
UNIDADES = 64
NOMBRES = ("DNN", "RNN", "LSTM", "GRU")

PRESETS = {
    "rápido": {"n": 4000, "ventana": 120, "horizonte": 24, "paso": 24, "epocas": 10},
    "del cuaderno": {"n": 16000, "ventana": 1000, "horizonte": 200, "paso": 50, "epocas": 20},
}


@dataclass(frozen=True)
class Particion:
    entrenamiento: np.ndarray
    validacion: np.ndarray
    prueba: np.ndarray
    media: float
    desvio: float

    def desnormalizar(self, datos: np.ndarray) -> np.ndarray:
        return np.asarray(datos, dtype=np.float64) * self.desvio + self.media


def serie_sintetica(n: int = 4000, ruido: float = RUIDO, semilla: int = SEMILLA) -> np.ndarray:
    if n < 100:
        raise ValueError("La serie necesita al menos 100 muestras.")

    t = np.arange(int(n), dtype=np.float64)
    serie = (
        BASE
        + TENDENCIA * t
        + AMPLITUD_LENTA * np.sin(2 * np.pi * t / PERIODO_LENTO)
        + AMPLITUD_RAPIDA * np.sin(2 * np.pi * t / PERIODO_RAPIDO)
    )
    if ruido > 0.0:
        serie = serie + np.random.default_rng(semilla).normal(0.0, ruido, int(n))
    return serie


def dividir(
    serie: np.ndarray,
    fraccion_train: float = 0.70,
    fraccion_val: float = 0.85,
) -> Particion:
    serie = np.asarray(serie, dtype=np.float64).ravel()
    if not 0.0 < fraccion_train < fraccion_val < 1.0:
        raise ValueError("Las fracciones tienen que cumplir 0 < train < validación < 1.")

    limite_train = int(len(serie) * fraccion_train)
    limite_val = int(len(serie) * fraccion_val)
    entrenamiento = serie[:limite_train]
    media = float(entrenamiento.mean())
    desvio = float(entrenamiento.std()) or 1.0

    return Particion(
        entrenamiento=(entrenamiento - media) / desvio,
        validacion=(serie[limite_train:limite_val] - media) / desvio,
        prueba=(serie[limite_val:] - media) / desvio,
        media=media,
        desvio=desvio,
    )


def crear_ventanas(
    senal: np.ndarray,
    ventana: int,
    horizonte: int,
    paso: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    senal = np.asarray(senal, dtype=np.float32).ravel()
    if ventana < 1 or horizonte < 1 or paso < 1:
        raise ValueError("La ventana, el horizonte y el paso tienen que ser positivos.")
    if len(senal) < ventana + horizonte:
        raise ValueError("La señal es más corta que la ventana más el horizonte.")

    entradas = []
    salidas = []
    for inicio in range(0, len(senal) - ventana - horizonte + 1, paso):
        entradas.append(senal[inicio : inicio + ventana])
        salidas.append(senal[inicio + ventana : inicio + ventana + horizonte])
    return np.asarray(entradas, dtype=np.float32), np.asarray(salidas, dtype=np.float32)


def construir_modelo(nombre: str, ventana: int, horizonte: int, unidades: int = UNIDADES):
    import tensorflow as tf

    if nombre == "DNN":
        capas = [
            tf.keras.layers.Input(shape=(ventana,)),
            tf.keras.layers.Dense(unidades, activation="relu"),
            tf.keras.layers.Dense(horizonte),
        ]
    elif nombre in ("RNN", "LSTM", "GRU"):
        recurrente = {
            "RNN": tf.keras.layers.SimpleRNN,
            "LSTM": tf.keras.layers.LSTM,
            "GRU": tf.keras.layers.GRU,
        }[nombre]
        capas = [
            tf.keras.layers.Input(shape=(ventana, 1)),
            recurrente(unidades),
            tf.keras.layers.Dense(horizonte),
        ]
    else:
        raise ValueError(f"Modelo desconocido: {nombre}. Opciones: {', '.join(NOMBRES)}.")
    return tf.keras.Sequential(capas, name=nombre)


def preparar_entrada(nombre: str, datos: np.ndarray) -> np.ndarray:
    datos = np.asarray(datos, dtype=np.float32)
    return datos if nombre == "DNN" else datos[..., None]


def entrenar(
    modelo,
    X: np.ndarray,
    Y: np.ndarray,
    X_validacion: np.ndarray,
    Y_validacion: np.ndarray,
    epocas: int = 10,
    lote: int = 32,
    tasa: float = 1e-3,
    semilla: int = SEMILLA,
):
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    tf.keras.utils.set_random_seed(semilla)
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=tasa),
        loss="mse",
        metrics=["mae"],
    )
    modelo.fit(
        X,
        Y,
        validation_data=(X_validacion, Y_validacion),
        epochs=int(epocas),
        batch_size=int(lote),
        verbose=0,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ],
    )
    return modelo


def predecir(modelo, X: np.ndarray) -> np.ndarray:
    return np.asarray(modelo.predict(X, verbose=0))


def metricas(real: np.ndarray, prediccion: np.ndarray) -> dict[str, float]:
    real = np.asarray(real, dtype=np.float64)
    prediccion = np.asarray(prediccion, dtype=np.float64)
    error = real - prediccion
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": float(np.mean(error**2)),
        "max": float(np.max(np.abs(error))),
    }

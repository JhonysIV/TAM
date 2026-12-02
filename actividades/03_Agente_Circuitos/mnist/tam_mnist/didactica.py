"""Las cuentas chicas que las pestañas muestran para explicar qué hacen las redes.

Todo lo de acá es aritmética verificable: convolución de un filtro, softmax, entropía
cruzada, superficie de costo y un descenso de gradiente de juguete. La idea es que la
pestaña muestre el número, no que lo afirme, y que los tests puedan comprobarlo.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Neurona:
    """Resultado de una neurona densa sobre una imagen: sus aportes y su activación."""

    aportes: tuple[tuple[int, float, float, float], ...]
    suma: float
    ordenada: float
    activacion: float


def neurona_densa(pesos: np.ndarray, ordenada: float, pixeles: np.ndarray, cuantos: int = 5) -> Neurona:
    """Calcula `relu(Σ wᵢxᵢ + b)` y devuelve los aportes más grandes.

    Cada fila de la tabla es `(píxel, xᵢ, wᵢ, wᵢ·xᵢ)`: se ve de dónde sale la suma. La
    activación es ReLU, que deja pasar lo positivo y apaga lo negativo.
    """
    entradas = np.asarray(pixeles, dtype=np.float64).ravel()
    pesos = np.asarray(pesos, dtype=np.float64).ravel()
    aportes = pesos * entradas
    orden = np.argsort(-np.abs(aportes))
    elegidos = tuple(
        (int(indice), float(entradas[indice]), float(pesos[indice]), float(aportes[indice]))
        for indice in orden[: max(1, cuantos)]
    )
    suma = float(aportes.sum() + ordenada)
    return Neurona(aportes=elegidos, suma=suma, ordenada=float(ordenada), activacion=max(0.0, suma))


def aplicar_kernel(imagen: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolución válida 2D: el filtro se desliza sin salirse de la imagen.

    Devuelve un mapa de tamaño `(alto − k + 1) × (ancho − k + 1)`: en cada posición, la
    suma de los productos entre el filtro y el parche que tiene debajo.
    """
    imagen = np.asarray(imagen, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if imagen.ndim != 2 or kernel.ndim != 2:
        raise ValueError("La imagen y el filtro tienen que ser matrices 2D.")
    alto_filtro, ancho_filtro = kernel.shape
    if alto_filtro > imagen.shape[0] or ancho_filtro > imagen.shape[1]:
        raise ValueError("El filtro no puede ser más grande que la imagen.")

    ventanas = np.lib.stride_tricks.sliding_window_view(imagen, kernel.shape)
    return np.einsum("ijkl,kl->ij", ventanas, kernel)


def max_pool(imagen: np.ndarray, tamano: int = 2) -> np.ndarray:
    """Se queda con el máximo de cada bloque de `tamano × tamano`."""
    imagen = np.asarray(imagen, dtype=np.float64)
    if tamano <= 0:
        raise ValueError("El tamaño del pooling tiene que ser positivo.")
    alto = imagen.shape[0] // tamano
    ancho = imagen.shape[1] // tamano
    recortada = imagen[: alto * tamano, : ancho * tamano]
    return recortada.reshape(alto, tamano, ancho, tamano).max(axis=(1, 3))


def productos_del_parche(parche: np.ndarray, kernel: np.ndarray) -> tuple[list[float], float]:
    """Los productos uno por uno y su suma: la cuenta que hace un filtro en una posición."""
    parche = np.asarray(parche, dtype=np.float64).ravel()
    kernel = np.asarray(kernel, dtype=np.float64).ravel()
    if parche.size != kernel.size:
        raise ValueError("El parche y el filtro tienen que tener el mismo tamaño.")
    productos = [float(valor * peso) for valor, peso in zip(parche, kernel)]
    return productos, float(sum(productos))


def softmax(valores: np.ndarray) -> np.ndarray:
    """Convierte números sueltos en probabilidades que suman 1, sin cambiar el orden."""
    valores = np.asarray(valores, dtype=np.float64).ravel()
    desplazados = valores - np.max(valores)  # estabilidad numérica, no cambia el resultado
    exponenciales = np.exp(desplazados)
    return exponenciales / exponenciales.sum()


def entropia_cruzada(probabilidades: np.ndarray, clase: int) -> float:
    """`−log(p_clase)`: cuánto castiga el modelo a la respuesta correcta.

    Es la misma cuenta que minimiza el entrenamiento: si le da 90 % a la clase correcta el
    costo es 0.105; si le da 1 %, es 4.6.
    """
    probabilidad = float(np.asarray(probabilidades, dtype=np.float64).ravel()[int(clase)])
    return float(-np.log(max(probabilidad, 1e-12)))


def superficie_costo(x: np.ndarray, y: np.ndarray, pendientes: np.ndarray, ordenadas: np.ndarray) -> np.ndarray:
    """MSE para cada combinación de pendiente y ordenada: el mapa que se minimiza."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    precio = np.asarray(pendientes, dtype=np.float64).ravel()
    corte = np.asarray(ordenadas, dtype=np.float64).ravel()
    error = y[None, None, :] - (precio[:, None, None] * x[None, None, :] + corte[None, :, None])
    return (error**2).mean(axis=2)


def descenso_gradiente(
    x: np.ndarray,
    y: np.ndarray,
    pasos: int = 200,
    tasa: float = 0.005,
    inicio: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float, float]]:
    """Recorre el camino que sigue el descenso de gradiente sobre el MSE.

    Devuelve `(pendiente, ordenada, costo)` por paso, arrancando en `inicio`. Sirve para
    dibujar cómo baja el error: es lo que hace el optimizador del cuaderno, en chiquito.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    pendiente, ordenada = float(inicio[0]), float(inicio[1])
    camino: list[tuple[float, float, float]] = []
    cantidad = x.size

    for _ in range(int(pasos)):
        prediccion = pendiente * x + ordenada
        error = prediccion - y
        costo = float((error**2).mean())
        camino.append((pendiente, ordenada, costo))
        gradiente_pendiente = float(2.0 * (error * x).mean())
        gradiente_ordenada = float(2.0 * error.mean())
        pendiente -= tasa * gradiente_pendiente
        ordenada -= tasa * gradiente_ordenada

    return camino


def comparticion_de_pesos(
    filtros: int = 32,
    lado_filtro: int = 3,
    canales: int = 1,
    lado_salida: int = 26,
) -> dict[str, int]:
    """Compara los pesos de una capa convolucional con una densa de la misma salida.

    La convolucional usa el mismo filtro en todas las posiciones: sus pesos son
    `filtros × lado² × canales + filtros`. La densa necesitaría uno por píxel de salida y
    por unidad: `lado_salida² × filtros`.
    """
    convolucional = filtros * lado_filtro * lado_filtro * canales + filtros
    densa = lado_salida * lado_salida * filtros
    return {
        "convolucional": convolucional,
        "densa_equivalente": densa,
        "factor": max(1, densa // max(convolucional, 1)),
    }

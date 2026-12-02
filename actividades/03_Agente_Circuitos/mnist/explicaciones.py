"""Paneles que explican las pestañas con la cuenta a la vista.

Cada función dibuja texto corto con la fórmula, y abajo la misma cuenta hecha sobre los
datos reales de la pestaña: la neurona con sus productos, el filtro sobre un parche, el
mapa de costo con el camino del descenso. La regla es que el número se calcule, no se
afirme, y que la explicación quepa en una pantalla.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from tam_mnist import didactica
from tam_mnist.comparacion import NOMBRE_DENSA, adapt_batch
from tam_mnist.preproceso import predict_probabilities

DENSA = r"""
### Qué hace una red densa, en una cuenta

Una **neurona** multiplica cada entrada por un peso, suma todo y le suma un número fijo:

$z = w_1x_1 + w_2x_2 + \dots + w_{784}x_{784} + b$

Si el resultado es positivo lo deja pasar; si es negativo lo apaga. Eso es **ReLU**, el
único giro no lineal de la red. Una capa de 64 neuronas hace esa cuenta 64 veces sobre los
mismos píxeles, cada una con sus propios pesos: en una línea, `h = ReLU(Wx + b)`.

La última capa devuelve **10 números**, uno por dígito, y **softmax** los convierte en
probabilidades que suman 1:

$\text{softmax}(z)_k = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$

El error que se minimiza es la **entropía cruzada**, $-\log p_{\text{correcta}}$: cuánta
probabilidad le faltó darle a la respuesta buena. Con 90 % el costo es 0.105; con 1 %, 4.6.
Esa es toda la teoría del entrenamiento.

**El límite de esta red:** no sabe que los píxeles forman una imagen. Los recibe como una
lista de 784 números sueltos, así que un 3 corrido cinco píxeles es, para ella, otra lista.
"""

CONVOLUCIONAL = r"""
### Qué hace un filtro, en una cuenta

Un filtro es una plantilla chiquita (3 × 3) que se desliza por la imagen. En cada posición
multiplica los 9 números que tiene debajo por sus 9 pesos y los suma:

$r(i,j) = \sum_{a=0}^{2}\sum_{b=0}^{2} w(a,b)\; x(i+a,\, j+b)$

El resultado es **un solo número**: cuánto se parece ese parche al patrón que busca el
filtro. Recorriendo toda la imagen queda un mapa de 26 × 26 que dice **dónde** aparece ese
patrón. Un filtro entrenado termina pareciéndose a un detector de bordes, esquinas o curvas.

**Por qué es más barato que una densa.** Ese filtro usa 9 pesos en toda la imagen: el mismo
patrón se busca en todas partes (eso se llama *compartir pesos*). Una capa densa que
produzca las mismas salidas necesitaría un peso por píxel y por salida. El número exacto
está abajo, y la diferencia es la razón por la que la convolucional tiene menos parámetros
que la densa.

**Max pooling** se queda con el máximo de cada bloque 2 × 2: resume la imagen y hace que un
corrimiento de un píxel no cambie tanto la respuesta.

$\text{pool}(r)(i,j) = \max\{r(2i,\,2j),\; r(2i,\,2j+1),\; r(2i+1,\,2j),\; r(2i+1,\,2j+1)\}$
"""

REGRESION = r"""
### La recta y su mapa

La recta tiene dos números: **pendiente** `w` y **ordenada** `b`. Elegirlos es buscar el
punto más bajo de un mapa: el costo de cada combinación posible.

$\hat{y} = wx + b$  ·  $\text{MSE}(w,b) = \dfrac{1}{n}\sum_i (y_i - \hat{y}_i)^2$

Ese número, el **error cuadrático medio**, es lo que se minimiza.

**¿Por qué al cuadrado?** Porque sin el cuadrado los errores de distinto signo se cancelan:
errores `−1, +1, −3` suman `−3` (como si no hubiera error), y al cuadrado suman `11`. Además,
minimizar el cuadrado equivale a suponer ruido gaussiano y quedarse con la hipótesis más
probable. Y el piso del costo es la varianza del ruido: `σ²`. Ningún modelo baja de ahí.

**Cómo se baja el mapa:** la fórmula cerrada salta directo al fondo,
$w = (X^T X)^{-1} X^T y$. El descenso de gradiente, que es lo que hace la red, mira la
pendiente del mapa en el punto donde está y da un paso cuesta abajo; repite. Ridge agrega un
castigo `λw²` que impide que la pendiente crezca de más para perseguir el ruido.
"""


def _figura():
    return plt.subplots(figsize=(6, 3.2))


def _mostrar(figura) -> None:
    st.pyplot(figura)
    plt.close(figura)


def render_explicacion_densa(artefacto, data=None) -> None:
    """Panel de la red densa: la neurona con sus productos y el paso de logits a probabilidades."""
    st.markdown(DENSA)

    with st.expander("Ver una neurona de esta red con la foto cargada", expanded=data is not None):
        if artefacto is None:
            st.info("Entrená las redes de comparación para ver la cuenta con pesos reales.")
            return
        modelo, _ = artefacto
        capa = next(capa for capa in modelo.layers if capa.get_weights())
        pesos, ordenadas = capa.get_weights()
        if data is None:
            st.caption(
                "Subí una foto en la carga compartida y acá aparece la cuenta de la neurona 1 "
                "sobre esos 784 píxeles."
            )
            return

        neurona = didactica.neurona_densa(pesos[:, 0], ordenadas[0], data.pixels)
        tabla = pd.DataFrame(
            [
                {"Píxel": indice, "xᵢ (0–1)": round(valor, 3), "wᵢ": round(peso, 3), "wᵢ·xᵢ": round(aporte, 3)}
                for indice, valor, peso, aporte in neurona.aportes
            ]
        )
        st.caption("Los 5 píxeles que más aportan a la neurona 1 de la primera capa:")
        st.dataframe(tabla, hide_index=True, width="stretch")
        st.markdown(
            f"Suma de los 784 aportes más la ordenada: **{neurona.suma:.2f}** → después de ReLU "
            f"la neurona entrega **{neurona.activacion:.2f}**."
        )

        prediccion = predict_probabilities(modelo, adapt_batch(NOMBRE_DENSA, data.pixels))
        probabilidades = np.asarray(
            [probabilidad for _, probabilidad in prediccion.ranking], dtype=np.float64
        )
        clases = [digito for digito, _ in prediccion.ranking]
        figura, eje = _figura()
        eje.bar([str(clase) for clase in clases], probabilidades, color="#15803d")
        eje.set(xlabel="dígito", ylabel="probabilidad", ylim=(0, 1), title="Salida de softmax")
        _mostrar(figura)
        st.caption(
            f"Entropía cruzada de la respuesta elegida ({prediccion.digit}): "
            f"−log({prediccion.confidence:.2f}) = "
            f"{didactica.entropia_cruzada(probabilidades, prediccion.digit):.2f}. "
            "Cuanto más chico, más segura la red."
        )


def render_explicacion_convolucional(artefacto, data=None) -> None:
    """Panel de la convolucional: la cuenta de un filtro y el mapa que produce."""
    st.markdown(CONVOLUCIONAL)

    parametros = didactica.comparticion_de_pesos()
    st.markdown(
        f"Esta capa tiene **{parametros['convolucional']:,} pesos**; una densa con la misma "
        f"salida necesitaría **{parametros['densa_equivalente']:,}**: "
        f"**{parametros['factor']} veces más**."
    )

    if artefacto is None:
        st.info("Entrená las redes de comparación para ver los filtros aprendidos.")
        return
    modelo, _ = artefacto
    filtros = modelo.get_layer("Convolucion_1").get_weights()[0]  # (3, 3, 1, 32)
    if data is None:
        st.caption("Subí una foto en la carga compartida para ver el filtro trabajando sobre ella.")
        return

    izquierda, derecha = st.columns([1, 2], gap="large")
    with izquierda:
        nombres = [f"Filtro {indice + 1} (aprendido)" for indice in range(filtros.shape[-1])]
        nombres += ["Preset: borde vertical", "Preset: borde horizontal", "Preset: promedio"]
        elegido = st.selectbox("Filtro que se desliza", nombres, index=0)
        if elegido.startswith("Preset: borde vertical"):
            kernel = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
        elif elegido.startswith("Preset: borde horizontal"):
            kernel = np.array([[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        elif elegido.startswith("Preset: promedio"):
            kernel = np.full((3, 3), 1.0 / 9.0)
        else:
            indice = int(elegido.split()[1]) - 1
            kernel = filtros[:, :, 0, indice]
        st.caption("Pesos del filtro elegido:")
        st.dataframe(
            pd.DataFrame(np.round(kernel, 2), columns=["a=0", "a=1", "a=2"]),
            hide_index=True,
            width="stretch",
        )

    respuesta = didactica.aplicar_kernel(data.pixels.reshape(28, 28), kernel)
    fila, columna = np.unravel_index(int(np.argmax(np.abs(respuesta))), respuesta.shape)
    parche = data.pixels.reshape(28, 28)[fila : fila + 3, columna : columna + 3]
    productos, suma = didactica.productos_del_parche(parche, kernel)

    with derecha:
        figura, ejes = plt.subplots(1, 3, figsize=(9, 3.4))
        ejes[0].imshow(data.pixels.reshape(28, 28), cmap="gray")
        ejes[0].add_patch(plt.Rectangle((columna - 0.5, fila - 0.5), 3, 3, edgecolor="#c2410c", facecolor="none", linewidth=1.5))
        ejes[0].set_title("Dónde se activa más", fontsize=9)
        ejes[1].imshow(respuesta, cmap="magma")
        ejes[1].plot(columna, fila, "o", color="#22d3ee", markersize=5)
        ejes[1].set_title("Mapa de respuesta 26 × 26", fontsize=9)
        agrupado = didactica.max_pool(np.clip(respuesta, 0, None), 2)
        ejes[2].imshow(agrupado, cmap="magma")
        ejes[2].set_title(f"Después de max pooling: {agrupado.shape[1]} × {agrupado.shape[0]}", fontsize=9)
        for eje in ejes:
            eje.axis("off")
        figura.tight_layout()
        _mostrar(figura)

    st.markdown(
        f"**La cuenta en el píxel que más responde** (fila {fila}, columna {columna}): "
        + " + ".join(f"{valor:.2f}" for valor in productos)
        + f" = **{suma:.2f}**."
    )
    st.caption(
        "Nueve multiplicaciones y una suma por cada posición: 26 × 26 = 676 posiciones. "
        "Ese es todo el trabajo de un filtro."
    )


def render_explicacion_regresion() -> None:
    """Panel de regresión: el mapa de costo y el camino del descenso, dibujados."""
    st.markdown(REGRESION)

    errores = np.array([-1.0, 1.0, -3.0])
    st.markdown(
        f"Sin elevar al cuadrado: {errores.sum():+.0f} (los signos se cancelan). "
        f"Al cuadrado: {float((errores**2).sum()):.0f} (cada error pesa lo que vale)."
    )

    x = np.linspace(-10, 10, 200)
    y = 3.0 * x + 1.0
    pendientes = np.linspace(0.5, 5.5, 90)
    ordenadas = np.linspace(-3.0, 5.0, 90)
    superficie = didactica.superficie_costo(x, y, pendientes, ordenadas)
    camino = didactica.descenso_gradiente(x, y, pasos=400, tasa=0.01)
    punto = np.unravel_index(int(superficie.argmin()), superficie.shape)

    izquierda, derecha = st.columns(2, gap="large")
    with izquierda:
        figura, eje = _figura()
        contorno = eje.contourf(pendientes, ordenadas, superficie.T, levels=24, cmap="viridis")
        figura.colorbar(contorno, ax=eje, label="MSE")
        eje.plot(
            [paso[0] for paso in camino],
            [paso[1] for paso in camino],
            color="#f97316",
            linewidth=2,
            label="camino del descenso",
        )
        eje.plot(pendientes[punto[0]], ordenadas[punto[1]], "*", color="white", markersize=14, label="mínimo")
        eje.set(xlabel="pendiente w", ylabel="ordenada b", title="Mapa del costo y cómo se baja")
        eje.legend(fontsize=8)
        _mostrar(figura)

    with derecha:
        figura, eje = _figura()
        eje.plot([costo for _, _, costo in camino], color="#15803d", linewidth=2)
        eje.set(
            xlabel="paso",
            ylabel="MSE",
            title="El error en cada paso del descenso",
            yscale="log",
        )
        _mostrar(figura)
        st.caption(
            f"Arranca en un costo de {camino[0][2]:.1f} y termina en {camino[-1][2]:.3f} "
            f"(pendiente {camino[-1][0]:.2f}, ordenada {camino[-1][1]:.2f}). "
            "Con datos con ruido, el camino se detiene cerca del mínimo, no encima."
        )

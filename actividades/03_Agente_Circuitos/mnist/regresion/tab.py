"""Pestaña de regresión: explicación del método y experimento interactivo.

El texto de arriba no es decoración: la pestaña tiene que enseñar qué se está midiendo
antes de mostrar el gráfico, porque el cuaderno del curso ajusta una recta exacta y así no
se puede distinguir "aprendió" de "despejó una ecuación".
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from explicaciones import render_explicacion_regresion
from cosine_timeseries import render_cosine_tab

from . import backend

MODELOS = ("Solución cerrada", "Ridge", "Red densa")


@st.cache_resource(show_spinner="Entrenando la red densa…")
def _red_densa(
    pendiente: float,
    ordenada: float,
    ruido: float,
    puntos: int,
    semilla: int,
    epocas: int,
) -> backend.Coeficientes:
    """Entrena `Dense(1)` una sola vez por combinación de controles, solo con entrenamiento."""
    x, y = backend.datos_lineales(pendiente, ordenada, ruido, puntos, semilla)
    entrenamiento, _ = backend.particion(len(x), semilla)
    return backend.entrenar_densa(
        x[entrenamiento], y[entrenamiento], epocas=epocas, semilla=semilla
    )


def _controles() -> dict:
    """Controles del experimento, en dos filas de columnas."""
    datos = st.columns(4)
    with datos[0]:
        pendiente = st.number_input("Pendiente real", value=3.0, step=0.5, format="%.1f")
    with datos[1]:
        ordenada = st.number_input("Ordenada real", value=1.0, step=0.5, format="%.1f")
    with datos[2]:
        ruido = st.slider("Ruido σ", min_value=0.0, max_value=10.0, value=2.0, step=0.5)
    with datos[3]:
        puntos = st.slider("Puntos", min_value=20, max_value=1000, value=200, step=20)

    modelo_columna, parametro_columna, semilla_columna = st.columns([2, 2, 1])
    with modelo_columna:
        modelo = st.selectbox("Estimador", MODELOS)
    with parametro_columna:
        if modelo == "Ridge":
            lam = st.slider("Penalización λ", 0.0, 500.0, 10.0, step=1.0)
            epocas = 100
        elif modelo == "Red densa":
            lam = 0.0
            epocas = st.slider("Épocas", 50, 1000, 600, step=50)
        else:
            lam = 0.0
            epocas = 100
    with semilla_columna:
        semilla = st.number_input("Semilla", value=42, step=1, min_value=0)

    return {
        "pendiente": pendiente,
        "ordenada": ordenada,
        "ruido": ruido,
        "puntos": puntos,
        "modelo": modelo,
        "lam": lam,
        "epocas": epocas,
        "semilla": semilla,
    }


def _ajustar(opciones: dict, x_entrenamiento, y_entrenamiento) -> tuple[backend.Coeficientes, str]:
    """Devuelve los coeficientes del estimador elegido, ajustado solo con entrenamiento."""
    if opciones["modelo"] == "Ridge":
        return (
            backend.ajuste_ridge(x_entrenamiento, y_entrenamiento, opciones["lam"]),
            f"λ = {opciones['lam']:.0f}",
        )
    if opciones["modelo"] == "Red densa":
        coeficientes = _red_densa(
            opciones["pendiente"],
            opciones["ordenada"],
            opciones["ruido"],
            opciones["puntos"],
            opciones["semilla"],
            opciones["epocas"],
        )
        return coeficientes, f"{opciones['epocas']} épocas"
    return backend.ajuste_cerrado(x_entrenamiento, y_entrenamiento), "sin regularización"


def _graficos(x, y, coeficientes, verdad, particion, sigma) -> None:
    """Dos vistas: el ajuste con su extrapolación y los residuos."""
    izquierda, derecha = st.columns(2, gap="large")

    with izquierda:
        figura, eje = plt.subplots(figsize=(6, 3.6))
        eje.scatter(x[particion == "prueba"], y[particion == "prueba"], s=12, color="#c2410c", label="prueba")
        eje.scatter(x[particion == "entrenamiento"], y[particion == "entrenamiento"], s=12, color="#1d4ed8", label="entrenamiento")

        rango = (float(x.min()) - 1.0, float(x.max()) + 5.0)
        t = np.linspace(*rango, 200)
        eje.plot(t, verdad.pendiente * t + verdad.ordenada, color="#111827", linewidth=1.2, linestyle="--", label="verdad")
        eje.plot(t, backend.predecir(coeficientes, t), color="#15803d", linewidth=2, label="ajuste")
        eje.axvspan(float(x.max()), rango[1], color="#fde68a", alpha=0.5)
        eje.set(xlabel="x", ylabel="y", title="Ajuste y extrapolación")
        eje.legend(fontsize=8)
        st.pyplot(figura)
        plt.close(figura)
        st.caption("La franja amarilla está fuera del rango entrenado: ahí se ve si el modelo extrapola.")

    with derecha:
        figura, eje = plt.subplots(figsize=(6, 3.6))
        residuo = y - backend.predecir(coeficientes, x)
        eje.scatter(x, residuo, s=12, color="#6b7280")
        eje.axhline(0.0, color="#111827", linewidth=1)
        eje.axhline(sigma, color="#c2410c", linestyle=":", linewidth=1)
        eje.axhline(-sigma, color="#c2410c", linestyle=":", linewidth=1)
        eje.set(xlabel="x", ylabel="y − ŷ", title="Residuos")
        st.pyplot(figura)
        plt.close(figura)
        st.caption("Si los residuos tienen forma (curva, embudo), el modelo no capturó algo; si son ruido, quedan entre las líneas ±σ.")


def _tabla(opciones: dict, x_entrenamiento, y_entrenamiento) -> None:
    """Compara los estimadores cerrados contra la verdad, ajustados con entrenamiento."""
    verdad = backend.Coeficientes(pendiente=opciones["pendiente"], ordenada=opciones["ordenada"])
    filas = [{"Estimador": "Verdad", "Pendiente": verdad.pendiente, "Ordenada": verdad.ordenada}]
    for nombre, coeficientes in (
        ("Solución cerrada", backend.ajuste_cerrado(x_entrenamiento, y_entrenamiento)),
        (
            f"Ridge (λ={opciones['lam']:.0f})",
            backend.ajuste_ridge(x_entrenamiento, y_entrenamiento, opciones["lam"]),
        ),
    ):
        filas.append(
            {"Estimador": nombre, "Pendiente": coeficientes.pendiente, "Ordenada": coeficientes.ordenada}
        )
    st.dataframe(
        pd.DataFrame(filas).style.format({"Pendiente": "{:.3f}", "Ordenada": "{:.3f}"}),
        hide_index=True,
        width="stretch",
    )


def _render_regresion_lineal() -> None:
    """Dibuja el experimento de regresión lineal."""
    st.subheader("Regresión lineal: qué se minimiza y cómo se resuelve")
    render_explicacion_regresion()
    st.divider()

    opciones = _controles()
    x, y = backend.datos_lineales(
        opciones["pendiente"], opciones["ordenada"], opciones["ruido"], opciones["puntos"], opciones["semilla"]
    )
    verdad = backend.Coeficientes(pendiente=opciones["pendiente"], ordenada=opciones["ordenada"])

    # La partición va primero: el estimador se ajusta solo con entrenamiento y se evalúa con
    # puntos que nunca vio. Al revés, el error de prueba es en-muestra y el piso σ² se viola.
    indice_entrenamiento, indice_prueba = backend.particion(len(x), opciones["semilla"])
    particion = np.array(["entrenamiento"] * len(x))
    particion[indice_prueba] = "prueba"

    coeficientes, nota = _ajustar(
        opciones, x[indice_entrenamiento], y[indice_entrenamiento]
    )

    prediccion = backend.predecir(coeficientes, x)
    resultado_train = backend.metricas(
        y[indice_entrenamiento], prediccion[indice_entrenamiento]
    )
    resultado_test = backend.metricas(y[indice_prueba], prediccion[indice_prueba])

    columnas = st.columns(4)
    columnas[0].metric("Estimador", opciones["modelo"], delta=nota, delta_color="off")
    columnas[1].metric("MSE prueba", f"{resultado_test['mse']:.3f}")
    columnas[2].metric("R² prueba", f"{resultado_test['r2']:.3f}")
    piso = opciones["ruido"] ** 2
    columnas[3].metric("Piso teórico σ²", f"{piso:.3f}", delta=f"MSE train {resultado_train['mse']:.3f}", delta_color="off")

    st.caption(
        f"Pendiente estimada {coeficientes.pendiente:.3f} (real {verdad.pendiente:.3f}), "
        f"ordenada {coeficientes.ordenada:.3f} (real {verdad.ordenada:.3f}). "
        f"MAE prueba {resultado_test['mae']:.3f}."
    )

    if opciones["modelo"] == "Red densa":
        st.caption(
            "La red arranca de pesos al azar y recibe `x` sin normalizar, así que con pocas "
            "épocas queda lejos de la fórmula cerrada; con 600 iguala a la solución exacta."
        )

    _graficos(x, y, coeficientes, verdad, particion, opciones["ruido"])
    st.divider()
    st.markdown("**Coeficientes recuperados**")
    _tabla(opciones, x[indice_entrenamiento], y[indice_entrenamiento])
    st.caption(
        "Con una sola variable y cientos de puntos, ridge casi no mueve la recta: su efecto "
        "aparece con pocos datos o muchas variables, que es el caso del Parcial 1."
    )


def render_regresion_tab() -> None:
    """Reúne los experimentos lineal y de aproximación del coseno."""
    lineal_tab, coseno_tab = st.tabs(["Regresión lineal", "Ajuste del coseno"])
    with lineal_tab:
        _render_regresion_lineal()
    render_cosine_tab(coseno_tab)

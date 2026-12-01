import runpy
import sys
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
MNIST_DIR = PROJECT_DIR / "mnist"
for import_path in (PROJECT_DIR, MNIST_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from app_mnist import render_integrated_mnist_tabs

st.set_page_config(
    page_title="Agente y Práctica MNIST",
    page_icon="🔢",
    layout="wide",
)

st.title("Agente de Circuitos y Práctica MNIST")
st.caption("Clasificación de dígitos, comparación de redes y consulta de documentos")

dense_tab, convolutional_tab, comparison_tab, agent_tab = st.tabs(
    ["🔵 Red densa", "🟣 Convolucional", "⚖️ Comparación", "▣ Agente"]
)

render_integrated_mnist_tabs(dense_tab, convolutional_tab, comparison_tab)

with agent_tab:
    runpy.run_path(str(PROJECT_DIR / "agent_ui.py"), run_name="agent_ui")

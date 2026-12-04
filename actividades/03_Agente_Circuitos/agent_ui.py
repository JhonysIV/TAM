"""Interfaz Streamlit retro para el agente local de Circuitos y Dispositivos."""

from pathlib import Path

import httpx
import streamlit as st
from ollama import ResponseError
from pypdf.errors import PdfReadError

from agent_backend import (
    answer_question,
    indexed_filenames,
    index_pdfs,
    open_vectorstore,
    remove_pdf,
)

MODELS = [
    "qwen2.5:1.5b",
    "llama3.2:3b",
    "qwen2.5:7b",
    "llama3.1:8b",
]
BASE_DOCUMENT = Path(__file__).resolve().parent / "docs" / "elementos_electronica.pdf"


def _index_documents(pdf_data: list[tuple[str, bytes]], document_topic: str) -> None:
    with st.spinner("Indexando documentos localmente; la primera vez puede tardar..."):
        try:
            st.session_state.vectorstore = index_pdfs(
                pdf_data,
                vectorstore=st.session_state.vectorstore,
                document_topic=document_topic.strip(),
            )
        except (httpx.ConnectError, OSError, PdfReadError, ResponseError, ValueError) as error:
            st.error(
                f"No se pudieron procesar los PDFs: {error} "
                "Verifica que Ollama siga activo y vuelve a intentar."
            )
        else:
            st.session_state.indexed_files = indexed_filenames(
                st.session_state.vectorstore
            )
            st.session_state.document_topic = document_topic.strip()
            st.success(
                f"Biblioteca local lista: {len(st.session_state.indexed_files)} "
                "documento(s). El índice se conservará para próximas sesiones."
            )


if __name__ == "__main__":
    st.set_page_config(
        page_title="Circuitos y Dispositivos | Agente local",
        page_icon="▣",
        layout="wide",
    )


st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --crt-bg: #0b0f0c;
        --crt-panel: #111912;
        --crt-green: #33ff66;
        --crt-amber: #ffb000;
        --crt-muted: #9ab89f;
    }
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        background: var(--crt-bg);
        color: var(--crt-green);
        font-family: "Fira Code", "Courier New", monospace;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        border-right: 2px solid var(--crt-green);
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    label, .stCaption {
        color: var(--crt-muted);
        font-family: "Fira Code", "Courier New", monospace;
    }
    h1, h2, h3 { color: var(--crt-green) !important; }
    [data-testid="stChatMessage"] {
        background: var(--crt-panel);
        border: 1px solid var(--crt-green);
        border-radius: 2px;
        box-shadow: 3px 3px 0 #18321e;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        border-color: var(--crt-amber);
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextInput"] input {
        background: var(--crt-panel);
        color: var(--crt-green);
        border: 1px solid var(--crt-green);
        font-family: "Fira Code", "Courier New", monospace;
    }
    .stButton > button {
        background: var(--crt-panel);
        color: var(--crt-green);
        border: 1px solid var(--crt-green);
        border-radius: 0;
        font-family: "Fira Code", "Courier New", monospace;
    }
    .stButton > button:hover {
        color: var(--crt-bg);
        background: var(--crt-green);
        border-color: var(--crt-green);
    }
    [data-testid="stFileUploader"] section {
        background: var(--crt-panel);
        border: 1px dashed var(--crt-amber);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("▣ CIRCUITOS Y DISPOSITIVOS")
st.caption("AGENTE LOCAL · OLLAMA · RESPUESTAS RESPALDADAS POR TUS DOCUMENTOS")

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.session_state.get("vectorstore") is None:
    st.session_state.vectorstore = open_vectorstore()
if st.session_state.get("vectorstore") is not None:
    st.session_state.indexed_files = indexed_filenames(st.session_state.vectorstore)
if "document_topic" not in st.session_state:
    st.session_state.document_topic = ""

with st.expander("PANEL DE CONTROL", expanded=True):
    model_name = st.selectbox("Modelo de Ollama", MODELS, index=0)
    uploaded_files = st.file_uploader(
        "PDFs de consulta (tema libre)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    document_topic = st.text_area(
        "Descripción del contenido (opcional)",
        value=st.session_state.document_topic,
        placeholder="Ejemplo: Ley de Ohm, resistencias y circuitos serie/paralelo.",
        help=(
            "Solo es informativa. La respuesta se limitará a la evidencia encontrada "
            "en el documento base o en los PDFs que cargues."
        ),
    )

    if BASE_DOCUMENT.is_file():
        st.caption(f"Documento base disponible: {BASE_DOCUMENT.name}")
        if st.button("INDEXAR DOCUMENTO BASE", use_container_width=True):
            try:
                base_pdf = BASE_DOCUMENT.read_bytes()
            except OSError as error:
                st.error(f"No se pudo leer el documento base: {error}")
            else:
                _index_documents([(BASE_DOCUMENT.name, base_pdf)], document_topic)

    if st.button("PROCESAR / INDEXAR PDF", use_container_width=True):
        if not uploaded_files:
            st.error("Selecciona al menos un archivo PDF.")
        else:
            pdf_data = [
                (uploaded_file.name, uploaded_file.getvalue())
                for uploaded_file in uploaded_files
            ]
            _index_documents(pdf_data, document_topic)

    if st.session_state.indexed_files:
        st.caption("ARCHIVOS INDEXADOS")
        for filename in st.session_state.indexed_files:
            name_column, action_column = st.columns([4, 1])
            with name_column:
                st.caption(f"› {filename}")
            with action_column:
                if st.button("QUITAR", key=f"remove_pdf_{filename}"):
                    remove_pdf(st.session_state.vectorstore, filename)
                    st.session_state.indexed_files = indexed_filenames(
                        st.session_state.vectorstore
                    )
                    st.rerun()
        if st.session_state.document_topic:
            st.caption("DESCRIPCIÓN DE CONTENIDO")
            st.caption(st.session_state.document_topic)

    if st.button("LIMPIAR CHAT", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("QUITAR DOCUMENTOS", use_container_width=True):
        st.session_state.vectorstore.delete_collection()
        st.session_state.vectorstore = open_vectorstore()
        st.session_state.indexed_files = []
        st.session_state.document_topic = ""
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "Ollama debe estar instalado y ejecutándose en este equipo. "
        "Los fragmentos indexados se guardan localmente en chroma_db/."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Escribe tu pregunta sobre los documentos...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    vectorstore = st.session_state.vectorstore
    history = [
        ("human" if message["role"] == "user" else "ai", message["content"])
        for message in st.session_state.messages[:-1][-8:]
    ]
    with st.chat_message("assistant"):
        spinner_text = (
            "Consultando los documentos locales..."
            if vectorstore is not None
            else "Preparando la respuesta..."
        )
        with st.spinner(spinner_text):
            try:
                response = answer_question(
                    vectorstore=vectorstore,
                    model_name=model_name,
                    question=question,
                    chat_history=history,
                )
            except httpx.ConnectError:
                st.error("No se pudo conectar con Ollama. Inícialo y vuelve a enviar la pregunta.")
            except ResponseError as error:
                st.error(f"Ollama no pudo responder: {error}")
            else:
                st.markdown(response)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )

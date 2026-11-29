"""Backend local de recuperación y agente para Circuitos y Dispositivos."""

import hashlib
import tempfile
import re
from pathlib import Path

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool

REFUSAL = (
    "No puedo responder a eso. Solo tengo permitido responder sobre Circuitos y "
    "Dispositivos."
)
NO_DOCUMENTS = (
    "Agrega un PDF a la carpeta docs/ o cárgalo desde el panel lateral."
)
RELEVANCE_THRESHOLD = 0.10
PROJECT_DIRECTORY = Path(__file__).resolve().parent
COLLECTION_NAME = "circuitos_dispositivos"
EMBEDDING_BATCH_SIZE = 8
GENERAL_QUESTION_PATTERNS = (
    r"\b(?:hola|buenos d[ií]as|buenas tardes|buenas noches|que tal)\b",
    r"\b(?:que puedes hacer|como puedes ayudar|cuales son tus funciones|"
    r"que preguntas puedes responder|para que sirves)\b",
)
OUT_OF_DOMAIN_PATTERNS = (
    r"\b(?:receta|programaci[oó]n|python|java|javascript|historia|"
    r"pol[ií]tica|deporte|f[uú]tbol|m[uú]sica|cine|medicina|derecho|"
    r"presidente|pa[ií]s|capital)\b",
)


def get_llm(model_name: str) -> ChatOllama:
    """Crea un modelo de chat servido localmente por Ollama."""
    return ChatOllama(
        model=model_name,
        temperature=0,
        num_ctx=4096,
        num_predict=500,
    )


def get_embeddings() -> OllamaEmbeddings:
    """Crea el modelo local de embeddings usado por Chroma."""
    return OllamaEmbeddings(model="nomic-embed-text")


def open_vectorstore() -> Chroma:
    """Crea una colección Chroma temporal en memoria."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
    )


def indexed_filenames(vectorstore: Chroma) -> list[str]:
    """Devuelve los nombres de PDF presentes en la colección."""
    metadata = vectorstore.get(include=["metadatas"])["metadatas"]
    return sorted({item["source"] for item in metadata if item.get("source")})


def index_pdfs(
    pdf_files: list[tuple[str, bytes]],
    vectorstore: Chroma | None = None,
    document_topic: str = "",
) -> Chroma:
    """Agrega fragmentos de PDFs a la colección Chroma persistente."""
    if not pdf_files:
        raise ValueError("Selecciona al menos un PDF para indexar.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    found_chunks = False
    skipped_existing = False
    if vectorstore is None:
        vectorstore = open_vectorstore()

    with tempfile.TemporaryDirectory(prefix="circuitos_pdfs_") as temp_dir:
        for index, (filename, content) in enumerate(pdf_files, start=1):
            safe_name = Path(filename).name or f"documento_{index}.pdf"
            file_hash = hashlib.sha256(content).hexdigest()
            pdf_path = Path(temp_dir) / f"{index}_{safe_name}"
            pdf_path.write_bytes(content)

            documents = PyPDFLoader(str(pdf_path)).load()
            for document in documents:
                document.metadata["source"] = safe_name
                document.metadata["page_number"] = document.metadata.get("page", 0) + 1
                document.metadata["file_hash"] = file_hash
                document.metadata["document_topic"] = document_topic.strip()
            chunks = splitter.split_documents(documents)
            if not chunks:
                continue

            found_chunks = True
            chunk_ids = [
                hashlib.sha256(f"{file_hash}:{chunk_index}".encode()).hexdigest()
                for chunk_index in range(len(chunks))
            ]
            existing_ids = set(
                vectorstore.get(
                    where={"file_hash": file_hash},
                    include=[],
                )["ids"]
            )
            if set(chunk_ids).issubset(existing_ids):
                skipped_existing = True
                continue

            for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                end = start + EMBEDDING_BATCH_SIZE
                vectorstore.add_documents(
                    chunks[start:end],
                    ids=chunk_ids[start:end],
                )

    if not found_chunks and not skipped_existing:
        raise ValueError("Los PDFs no contienen texto que se pueda indexar.")

    return vectorstore


def _create_executor(
    vectorstore: Chroma,
    model_name: str,
    document_topic: str = "",
) -> AgentExecutor:
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 4, "score_threshold": RELEVANCE_THRESHOLD},
    )
    document_prompt = PromptTemplate.from_template(
        "[{source}, pág. {page_number}] {page_content}"
    )
    search_tool = create_retriever_tool(
        retriever,
        "buscar_en_pdfs",
        "Busca evidencia textual en los PDFs cargados sobre el tema indicado. "
        "Usa la pregunta en español.",
        document_prompt=document_prompt,
    )
    tools = [search_tool]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Eres un profesional especialista en Circuitos y Dispositivos "
                "Electrónicos. Responde en español y utiliza buscar_en_pdfs antes "
                "de contestar cada pregunta. Solo puedes afirmar información que "
                "esté explícitamente respaldada por los fragmentos recuperados; "
                "no uses conocimientos externos ni completes datos faltantes. "
                f"Estos documentos fueron descritos por el usuario como: "
                f"{document_topic or 'tema no especificado'}. "
                "Solo responde preguntas dentro de ese tema documentado. "
                "Si la pregunta no pertenece al tema, si los fragmentos no "
                "respaldan una respuesta o si no encuentras evidencia, "
                f"responde exclusivamente: {REFUSAL} "
                "Cuando respondas, incluye citas breves con el nombre del archivo "
                "y la página indicados en los fragmentos.",
            ),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(
        llm=get_llm(model_name),
        tools=tools,
        prompt=prompt,
    )
    return AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=3,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
        verbose=False,
    )


def answer_question(
    vectorstore: Chroma | None,
    model_name: str,
    question: str,
    chat_history: list[tuple[str, str]] | None = None,
    document_topic: str = "",
) -> str:
    """Responde preguntas de circuitos; usa PDFs solo cuando están disponibles."""
    normalized_question = re.sub(r"[^\w\s]", "", question, flags=re.UNICODE).strip().lower()

    if any(re.search(pattern, normalized_question) for pattern in GENERAL_QUESTION_PATTERNS):
        return (
            "Soy un asistente especializado en Circuitos y Dispositivos "
            "Electrónicos. Puedo explicar conceptos, leyes, componentes, "
            "análisis de circuitos, semiconductores y ayudarte a resolver "
            "ejercicios paso a paso. También puedo citar PDFs cuando cargues "
            "documentos en el panel lateral."
        )

    if any(re.search(pattern, normalized_question) for pattern in OUT_OF_DOMAIN_PATTERNS):
        return REFUSAL

    llm = get_llm(model_name)
    history_text = ""
    if chat_history:
        history_text = "\n".join(
            f"{'Usuario' if role == 'human' else 'Asistente'}: {text}"
            for role, text in chat_history[-6:]
        )

    if vectorstore is not None:
        matches = vectorstore.similarity_search_with_relevance_scores(question, k=6)
        usable_matches = [
            (document, score)
            for document, score in matches
            if score >= RELEVANCE_THRESHOLD
        ]
        if usable_matches:
            context_parts = [
                f"[{document.metadata.get('source', 'PDF')}, "
                f"pág. {document.metadata.get('page_number', 0)}] "
                f"{document.page_content}"
                for document, _ in usable_matches
            ]
            document_context = "\n\n".join(context_parts)
            direct_prompt = (
                "Eres un profesional especialista en Circuitos y Dispositivos "
                "Electrónicos. Responde en español usando únicamente los "
                "fragmentos siguientes. Incluye citas breves con archivo y página.\n"
                f"Tema declarado del documento: {document_topic or 'no especificado'}.\n"
                f"Fragmentos recuperados:\n{document_context}\n\n"
                f"{history_text}\nUsuario: {question}\nAsistente:"
            )
            return llm.invoke(direct_prompt).content.strip()
        if document_topic:
            return (
                "No encontré evidencia suficiente en los documentos cargados para "
                f"responder sobre «{document_topic}»."
            )

    direct_prompt = (
        "Eres un profesional especialista en Circuitos y Dispositivos Electrónicos. "
        "Responde siempre en español. Trata exclusivamente temas de circuitos "
        "eléctricos, electrónica, dispositivos semiconductores, señales y "
        "componentes. Explica conceptos sencillos de forma clara y no inventes "
        "datos de fuentes bibliográficas. Si la pregunta no trata sobre este "
        f"tema, responde exclusivamente: {REFUSAL}\n"
        f"{history_text}\nUsuario: {question}\nAsistente:"
    )
    return llm.invoke(direct_prompt).content.strip()

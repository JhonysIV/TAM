---
name: circuito-agent-local-harness
description: Arnés estricto para construir un asistente local en Streamlit especializado en Circuitos y Dispositivos usando exclusivamente Ollama (sin APIs de pago) y los patrones de LangChain 0.3.x del cuaderno agentes_colab.ipynb.
---

# Arnés de Desarrollo: Agente Local de Circuitos y Dispositivos

## 1. Economía de Tokens e Inmutabilidad (Prioridad Máxima)
- **Prohibido modificar `agentes_colab.ipynb`:** Léelo exclusivamente como referencia arquitectónica. Todo el código del proyecto debe crearse en archivos nuevos (`app.py`, `agent_backend.py`, `requirements.txt`).
- **Ahorro de tokens al inspeccionar:** Al leer `agentes_colab.ipynb`, extrae únicamente el contenido de las celdas de código (`source`). Ignora por completo salidas (`outputs`), metadatos y bloques base64 para no desperdiciar contexto.
- **Código conciso y sin sobreingeniería:** No crees carpetas innecesarias, tests pesados ni múltiples capas de abstracción. Mantén toda la lógica separada únicamente en dos archivos Python limpios: `agent_backend.py` (lógica LangChain + Ollama) y `app.py` (interfaz Streamlit).

## 2. Stack Obligatorio (100 % Local y Basado en `agentes_colab.ipynb`)
- **Cero APIs de pago:** Prohibido usar `OpenAI`, `ChatOpenAI`, `GoogleGenerativeAI` o pedir `OPENAI_API_KEY` / `GOOGLE_API_KEY`. Todo debe correr localmente con **Ollama**.
- **Versiones fijas (`LangChain 0.3.x`):** Usa exclusivamente las librerías y patrones vistos en `agentes_colab.ipynb`:
  - `langchain` (`0.3.x`), `langchain-core`, `langchain-community`, `langchain-chroma`, `langchain-ollama`, `pypdf`, `streamlit`.
  - Carga y fragmentación: `PyPDFLoader` + `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`.
  - Base vectorial: `Chroma` en memoria con `OllamaEmbeddings(model="nomic-embed-text")`.
  - Agente y herramientas: `create_retriever_tool`, `create_tool_calling_agent` y `AgentExecutor`.
- **Modelos livianos y escalables:**
  - Configura como modelo LLM por defecto un modelo liviano de Ollama con soporte nativo de *tool calling* (ej. `qwen2.5:1.5b` o `llama3.2:3b`).
  - Expón una lista de modelos en la barra lateral de Streamlit (`qwen2.5:1.5b`, `llama3.2:3b`, `qwen2.5:7b`, `llama3.1:8b`) para que el usuario pueda cambiar a un modelo más potente cuando quiera sin tocar el código.
  - En `AgentExecutor`, fija siempre `max_iterations=3` y `handle_parsing_errors=True` para evitar bucles infinitos en modelos pequeños.

## 3. Regla de Dominio y Guardrail Estricto
- **Rol único:** El agente es un especialista en **Circuitos y Dispositivos Electrónicos** que responde únicamente a partir de los documentos PDF cargados por el usuario.
- **Restricción absoluta:** Si el usuario pregunta cualquier tema ajeno a circuitos y dispositivos, o si la respuesta no está respaldada en los PDFs subidos, el agente tiene prohibido inventar o responder con conocimiento general. Debe responder únicamente con esta frase corta (o una variación mínima de la misma):
  > *"No puedo responder a eso. Solo tengo permitido responder sobre Circuitos y Dispositivos basándome en los documentos estructurados que me has proporcionado."*
- **Si no hay PDFs cargados:** Si el usuario escribe antes de subir un PDF, el agente debe indicar brevemente que primero debe cargar al menos un documento PDF en el panel lateral.

## 4. Interfaz Web (Streamlit con Estética Retro)
- Implementa un chat interactivo estilo ChatGPT/Gemini usando `st.chat_message`, `st.chat_input` y `st.session_state` para conservar el historial de conversación.
- Aplica CSS personalizado mediante `st.markdown(..., unsafe_allow_html=True)` para dar una **estética retro de terminal/computadora clásica**: fondo oscuro (`#0b0f0c`), tipografía monoespaciada (`Courier New` / `Fira Code`), bordes marcados estilo píxel o CRT y acentos en verde fósforo (`#33ff66`) o ámbar (`#ffb000`).
- Incluye en el `st.sidebar`: selector de modelo de Ollama, cargador múltiple de archivos PDF (`accept_multiple_files=True`), botón para indexar los PDFs y botón para limpiar el chat.
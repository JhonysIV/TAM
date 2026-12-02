# Agente de Circuitos y Práctica MNIST

La app reúne cinco pestañas en una sola interfaz de Streamlit: red densa, red
convolucional, regresión, pronósticos DNN/RNN de series de tiempo y agente local de
Circuitos y Dispositivos.

La pestaña de regresión incluye dos experimentos: ajuste lineal con ruido y aproximación
de una señal coseno con una red densa configurable. El coseno es una regresión de amplitud
en función del tiempo, no un pronóstico autoregresivo.

La pestaña de series de tiempo permite elegir entre una serie sintética de sensor y el coseno,
entrenar arquitecturas DNN/RNN sobre ventanas temporales y revisar las métricas, curvas de
aprendizaje y pronósticos directos y extendidos. La serie sintética separa su componente
predecible del ruido aleatorio para mostrar por qué ese ruido futuro no se puede reproducir
punto a punto.

## Instalación y ejecución

Desde esta carpeta, activa el entorno existente e instala las dependencias una sola vez:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Entrena las dos redes MNIST una vez (los artefactos quedan en `mnist/modelo/`):

```bash
python mnist/entrenar_comparacion.py
```

Inicia la interfaz completa con:

```bash
streamlit run app.py
```

La pestaña del agente también requiere Ollama ejecutándose localmente, con los
modelos de chat disponibles en su selector y `nomic-embed-text` para indexar PDFs.
El documento base `docs/elementos_electronica.pdf` se indexa con el botón **INDEXAR
DOCUMENTO BASE**. No se afina el modelo: se crean embeddings locales una vez, se guardan
en `chroma_db/` y cada pregunta consulta como máximo cuatro fragmentos relevantes, en vez
de enviar las 214 páginas al modelo. Solo considera fragmentos con una similitud de al menos
0.50; si no encuentra evidencia suficiente en el documento base o en un PDF cargado, se
abstiene en vez de contestar con conocimiento general del modelo. Los PDFs cargados pueden
tratar cualquier tema, pero las respuestas deben estar respaldadas por su contenido.

La práctica MNIST fue incorporada desde
[TAM-Curso-2026](https://github.com/codebycristian-dev/TAM-Curso-2026).

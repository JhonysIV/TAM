# Agente de Circuitos y Práctica MNIST

La app reúne cinco pestañas en una sola interfaz de Streamlit: red densa, red
convolucional, regresión, pronósticos DNN/RNN de series de tiempo y agente local de
Circuitos y Dispositivos.

La pestaña de regresión incluye dos experimentos: ajuste lineal con ruido y aproximación
de una señal coseno con una red densa configurable. El coseno es una regresión de amplitud
en función del tiempo, no un pronóstico autoregresivo.

La pestaña de series de tiempo replica la receta del cuaderno: genera una serie sintética
con tendencia, dos ciclos y ruido; hace una partición cronológica 70/15/15; normaliza con
las estadísticas del entrenamiento; crea ventanas deslizantes; y compara DNN, RNN, LSTM y
GRU sobre el mismo horizonte. La prueba no se mezcla con el pasado y permite medir si el
modelo realmente pronostica valores futuros.

Las pestañas MNIST comparten la imagen cargada y muestran tanto la red densa 64-16 del
cuaderno como la densa 64-64 y la convolucional. Incluyen explicaciones visuales de las
operaciones y comparan las dos últimas sobre la misma entrada. Las redes de comparación usan
MNIST, 5 épocas, lotes de 128, validación del 10 % y semilla 42.

## Instalación y ejecución

Desde esta carpeta, activa el entorno existente e instala las dependencias una sola vez:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Entrena las redes MNIST una vez (los artefactos quedan en `mnist/modelo/`):

```bash
python mnist/entrenar_modelo.py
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
de enviar las 214 páginas al modelo. Recupera hasta ocho candidatos y acepta los que superan
0.50 de relevancia o tienen relevancia moderada con términos clave compartidos con la
pregunta. Si no encuentra evidencia suficiente en el documento base o en un PDF cargado, se
abstiene en vez de contestar con conocimiento general del modelo. Los PDFs cargados pueden
tratar cualquier tema; cada archivo se puede quitar individualmente desde la lista de
documentos indexados.

La práctica MNIST fue incorporada desde
[TAM-Curso-2026](https://github.com/codebycristian-dev/TAM-Curso-2026).

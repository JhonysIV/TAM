# Agente de Circuitos y Práctica MNIST

La app reúne cuatro pestañas en una sola interfaz de Streamlit: red densa, red
convolucional, comparación de ambas y agente local de Circuitos y Dispositivos.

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

La práctica MNIST fue incorporada desde
[TAM-Curso-2026](https://github.com/codebycristian-dev/TAM-Curso-2026).

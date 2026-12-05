# Priorización de llamadas para depósitos a plazo (Bank Marketing)

Dashboard interactivo de la **Solemne III – Introducción a la Ciencia de Datos** (Universidad San Sebastián, Grupo 7).

Ayuda al **jefe de marketing** de un banco a decidir **qué clientes incluir en la lista de llamadas de la próxima campaña de depósitos a plazo y en qué orden contactarlos**, usando un modelo de clasificación (random forest) entrenado con el conjunto *Bank Marketing* de UCI.

- **Aplicación publicada:** `[agregar aquí la URL de Streamlit Community Cloud]`
- **Cuaderno del análisis (Colab):** https://colab.research.google.com/drive/1BNKhnuqUo_2VWde5Y66HOc-0Cz8LrKvA?usp=sharing
- **Fuente de datos:** [Bank Marketing – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) (S. Moro, P. Rita y P. Cortez), archivo `bank-full.csv`.

## Qué incluye el dashboard

| Pestaña | Contenido |
|---|---|
| **Resumen** | Contexto, usuario y decisión, fuente de datos, hallazgo principal con su implicación, métricas del modelo en el conjunto de prueba y contraste con el criterio de éxito. |
| **Explorar resultados** | Métricas, matriz de confusión, curva de captación y curva de precisión/recall que se actualizan con los **controles** de la barra lateral: umbral de decisión y segmento de clientes. |
| **Evaluar un cliente** | Formulario para ingresar un cliente nuevo. Devuelve su puntaje y si conviene llamarlo; ante datos faltantes o inválidos muestra mensajes claros sin detener la aplicación. |
| **Modelo y limitaciones** | Cómo se construyó el modelo, comparación con la línea base, importancia de variables (con selector de cantidad) y limitaciones. |

## Cómo ejecutarla localmente

Requisitos: **Python 3.13** (la misma versión usada en el cuaderno) y conexión a internet para descargar los datos de UCI la primera vez.

```bash
# 1. Clonar el repositorio
git clone <URL-de-este-repositorio>
cd <carpeta-del-repositorio>

# 2. Crear y activar un entorno virtual
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Instalar las dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
streamlit run app.py
```

La aplicación se abre en `http://localhost:8501`. La primera carga descarga los datos de UCI y entrena el modelo (1 a 2 minutos); luego queda en caché.

**Sin internet:** descargue `bank-full.csv` desde la ficha de UCI (dentro de `bank.zip`) y colóquelo en la misma carpeta que `app.py`; la aplicación lo usará automáticamente.

## Reproducibilidad

La aplicación repite el procedimiento del cuaderno con la semilla del grupo (7):

1. Muestra estratificada del 80 % de `bank-full.csv` (36.168 registros).
2. Preparación: se eliminan `duration`, `contact`, `campaign`, `day` y `month`; se recodifica `poutcome`, se pasan las binarias a 0/1, se aplica *one-hot* y se crean `edad_extrema`, `log_balance` y `sin_creditos` (33 variables).
3. Partición 70/30 estratificada (25.317 entrenamiento y 10.851 prueba).
4. Random forest (300 árboles, `max_depth = 8`, `min_samples_leaf = 10`, `class_weight = "balanced_subsample"`).
5. Umbral: el de mayor precisión que logra recall ≥ 0,60 en validación cruzada de 5 folds sobre entrenamiento.

Con las versiones fijadas en `requirements.txt` (las mismas del cuaderno), las métricas de prueba coinciden con el Cuaderno 1, celdas 23 y 24: recall 0,6202, precisión 0,2463 y AP 0,3915.

## Archivos

```
app.py            Aplicación Streamlit (datos, modelo, visualizaciones y formulario)
requirements.txt  Dependencias con versiones fijas
README.md         Este archivo
```

## Publicación en Streamlit Community Cloud

1. Subir estos archivos a un repositorio público de GitHub.
2. En https://share.streamlit.io elegir **Create app**, seleccionar el repositorio, la rama `main` y el archivo `app.py`.
3. En **Advanced settings**, elegir **Python 3.13** y presionar **Deploy**.

## Integrantes

Marcelo Arenas, Cristian Galleguillos, Matias Jaramillo, Juan Osorio y Álvaro Vergara.

from pathlib import Path
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Rutas base del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
LOGS_DIR = BASE_DIR / "logs"

# Crear directorios si no existen
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, 
                  FIGURES_DIR, METRICS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Configuracion del dataset
DATASET_CONFIG = {
    "nombre": "processed.cleveland.data",
    "nombre_alternativo": "cleveland.data",
    "url_descarga": "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
    "nombres_columnas": [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num'
    ],
    # IMPORTANTE: -9 es el valor centinela que usa UCI para datos faltantes
    "valores_nulos": ['?', 'NA', 'null', '', -9, -9.0, '-9', '-9.0']
}

# Configuracion del modelo
MODEL_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "cv_folds": 5,
    "modelo_default": "RandomForest"
}

# Mapeo de valores categoricos
SEX_MAPPING = {0: "Mujer", 1: "Hombre"}
CP_MAPPING = {
    0: "Angina tipica",
    1: "Angina atipica",
    2: "Dolor no anginoso",
    3: "Asintomatico"
}
THAL_MAPPING = {3: "Normal", 6: "Defecto fijo", 7: "Defecto reversible"}
SLOPE_MAPPING = {1: "Ascendente", 2: "Plana", 3: "Descendente"}
RESTECG_MAPPING = {
    0: "Normal",
    1: "Anormalidad ST-T",
    2: "Hipertrofia ventricular izquierda"
}

# Informacion del dataset (para documentacion)
DATASET_INFO = {
    "titulo": "Heart Disease Dataset - Cleveland",
    "origen": "Cleveland Clinic Foundation",
    "investigador": "Robert Detrano, M.D., Ph.D.",
    "ano": 1988,
    "total_muestras": 303,
    "total_atributos_usados": 14,
    "distribucion_esperada": {
        "num_0": 164,
        "num_1": 55,
        "num_2": 36,
        "num_3": 35,
        "num_4": 13
    },
    "citacion": (
        "Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., "
        "Schmid, J., Sandhu, S., Guppy, K., Lee, S., & Froelicher, V. (1989). "
        "International application of a new probability algorithm for the "
        "diagnosis of coronary artery disease. American Journal of Cardiology, "
        "64, 304-310."
    )
}

# Configuracion de logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = LOGS_DIR / "app.log"
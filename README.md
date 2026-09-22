# Heart Disease Assistant

Asistente de análisis clínico para predicción de enfermedades cardíacas usando machine learning sobre el dataset de Cleveland del UCI Machine Learning Repository.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Tabla de Contenidos

- [Descripción](#descripción)
- [Características](#características)
- [Resultados Esperados](#resultados-esperados)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Instalación](#instalación)
- [Uso](#uso)
- [Dataset](#dataset)
- [Variables del Dataset](#variables-del-dataset)
- [Modelos Implementados](#modelos-implementados)
- [Análisis Demográfico](#análisis-demográfico)
- [Resultados Generados](#resultados-generados)
- [Tests](#tests)
- [Citación](#citación)
- [Agradecimientos](#agradecimientos)
- [Licencia](#licencia)

## Descripción

Este proyecto implementa un **asistente de análisis clínico** que utiliza técnicas de machine learning para predecir la presencia de enfermedades cardíacas a partir de datos clínicos de pacientes.

El sistema está construido sobre el **Heart Disease Dataset** de la Cleveland Clinic Foundation (UCI Machine Learning Repository), uno de los datasets más utilizados en la literatura científica para problemas de clasificación médica.

### Objetivos

- Analizar el dataset de enfermedades cardíacas de Cleveland
- Realizar análisis demográfico detallado (distribución por sexo y edad)
- Entrenar y comparar múltiples modelos de clasificación
- Identificar las características clínicas más relevantes
- Predecir la presencia de enfermedad cardíaca en nuevos pacientes

## Características

- **Carga automática del dataset**: Busca el archivo `processed.cleveland.data` en ubicaciones comunes del sistema
- **Validación de datos**: Verifica integridad contra la documentación oficial de UCI (303 pacientes, 206 hombres, 97 mujeres)
- **Análisis demográfico completo**: Distribución por sexo, edad y enfermedad
- **Visualizaciones profesionales**: 8+ gráficos guardados automáticamente en `reports/figures/`
- **Múltiples modelos**: Random Forest, Gradient Boosting, Logistic Regression
- **Validación cruzada**: 5-fold CV para evaluar robustez
- **Evaluación detallada**: Matriz de confusión, curva ROC, importancia de características
- **Persistencia del modelo**: Guarda y carga modelos entrenados con `joblib`
- **Sistema de logging centralizado**: Logs en consola y archivo
- **Estructura modular**: Código organizado por responsabilidades
- **Tests unitarios**: Cobertura de funcionalidades críticas

## Resultados Esperados

Con el dataset de Cleveland (303 pacientes), el sistema debe mostrar:

### Distribución demográfica

| Categoría | Cantidad | Porcentaje |
|-----------|----------|------------|
| **Total** | **303** | **100%** |
| Hombres | 206 | 68.0% |
| Mujeres | 97 | 32.0% |

### Distribución de enfermedad

| Valor | Significado | Cantidad | Porcentaje |
|-------|-------------|----------|------------|
| 0 | Sin enfermedad | 164 | 54.1% |
| 1 | Enfermedad leve | 55 | 18.2% |
| 2 | Enfermedad moderada | 36 | 11.9% |
| 3 | Enfermedad severa | 35 | 11.6% |
| 4 | Enfermedad muy severa | 13 | 4.3% |

### Rendimiento esperado de modelos

| Modelo | Accuracy (test) | CV Mean |
|--------|-----------------|---------|
| **Random Forest** | **~86.7%** | **~82.2%** |
| Gradient Boosting | ~80.0% | ~76.3% |
| Logistic Regression | ~83.3% | ~82.2% |

### Estadísticas de edad

- Rango: **29 - 77 años**
- Promedio: **54.4 años**
- Mediana: **56 años**
- Desviación estándar: **9.0**

## Estructura del Proyecto
heart-disease-assistant/
│
├── README.md # Este archivo
├── requirements.txt # Dependencias del proyecto
├── setup.py # Configuración del paquete
├── .gitignore # Archivos a ignorar en git
├── .env.example # Ejemplo de variables de entorno
│
├── config/
│ ├── init.py
│ └── settings.py # Configuración global
│
├── data/
│ ├── raw/ # Datos originales (NO subir a git)
│ │ ├── .gitkeep
│ │ ├── processed.cleveland.data # ← Archivo principal
│ │ └── heart-disease.names # Documentación oficial
│ ├── processed/ # Datos procesados
│ │ └── .gitkeep
│ └── external/ # Datos externos
│ └── .gitkeep
│
├── docs/
│ └── dataset_info.md # Documentación del dataset
│
├── src/
│ ├── init.py
│ │
│ ├── data/
│ │ ├── init.py
│ │ ├── loader.py # Carga de datos
│ │ ├── validator.py # Validación
│ │ └── preprocessor.py # Preprocesamiento
│ │
│ ├── features/
│ │ ├── init.py
│ │ └── builder.py # Ingeniería de features
│ │
│ ├── models/
│ │ ├── init.py
│ │ ├── trainer.py # Entrenamiento
│ │ ├── evaluator.py # Evaluación
│ │ └── predictor.py # Predicciones
│ │
│ ├── visualization/
│ │ ├── init.py
│ │ ├── eda_plots.py # Gráficos exploratorios
│ │ └── model_plots.py # Gráficos del modelo
│ │
│ ├── analysis/
│ │ ├── init.py
│ │ └── demographics.py # Análisis demográfico
│ │
│ └── utils/
│ ├── init.py
│ ├── logger.py # Sistema de logs
│ └── file_finder.py # Búsqueda de archivos
│
├── notebooks/
│ └── exploratory_analysis.ipynb # Jupyter notebook
│
├── tests/
│ ├── init.py
│ ├── test_data_loader.py
│ ├── test_preprocessor.py
│ ├── test_models.py
│ └── test_demographics.py
│
├── scripts/
│ ├── train.py # Script de entrenamiento
│ └── predict.py # Script de predicción
│
├── models/ # Modelos entrenados
│ └── .gitkeep
│
├── reports/
│ ├── figures/ # Gráficos generados
│ │ └── .gitkeep
│ ├── metrics/ # Métricas en JSON
│ │ └── .gitkeep
│ └── informe_final.md # Informe final (opcional)
│
├── logs/ # Archivos de log
│ └── .gitkeep
│
├── verificar_datos.py # Script de verificación
├── preguntas.py # Menú interactivo
└── main.py # Punto de entrada principal

## Instalación

### Requisitos previos

- Python 3.9 o superior
- pip (gestor de paquetes)
- Git (opcional, para clonar)

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/heart-disease-assistant.git
cd heart-disease-assistant

# 2. Crear entorno virtual
python -m venv venv

# 3. Activar entorno virtual
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Instalar dependencias
pip install -r requirements.txt

# 5. (Opcional) Instalar como paquete
pip install -e .

Uso
1. Verificar el dataset
Antes de ejecutar el análisis, verifica que el dataset esté completo:

bash
python verificar_datos.py
Salida esperada:

text
[1] Total de muestras: 303
    Esperado: 303 -> OK

[4] Distribucion del target (num):
    num_0: 164 (esperado: 164) -> OK
    num_1: 55 (esperado: 55) -> OK
    num_2: 36 (esperado: 36) -> OK
    num_3: 35 (esperado: 35) -> OK
    num_4: 13 (esperado: 13) -> OK

[OK] Total de muestras == 303
[OK] Hombres == 206
[OK] Mujeres == 97

RESULTADO: TODAS LAS VERIFICACIONES PASARON
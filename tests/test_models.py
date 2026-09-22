import pytest
import pandas as pd
import numpy as np
from src.models.trainer import ModelTrainer
from src.data.preprocessor import DataPreprocessor


@pytest.fixture
def datos_entrenamiento():
    """Datos de ejemplo para entrenamiento"""
    np.random.seed(42)
    n = 200
    
    df = pd.DataFrame({
        'age': np.random.randint(30, 80, n),
        'sex': np.random.choice([0, 1], n),
        'cp': np.random.choice([0, 1, 2, 3], n),
        'trestbps': np.random.randint(100, 180, n),
        'chol': np.random.randint(150, 350, n),
        'fbs': np.random.choice([0, 1], n),
        'restecg': np.random.choice([0, 1, 2], n),
        'thalach': np.random.randint(80, 180, n),
        'exang': np.random.choice([0, 1], n),
        'oldpeak': np.random.uniform(0, 5, n),
        'slope': np.random.choice([1, 2, 3], n),
        'ca': np.random.choice([0, 1, 2, 3], n),
        'thal': np.random.choice([3, 6, 7], n),
        'num': np.random.choice([0, 1, 2], n)
    })
    
    preprocessor = DataPreprocessor()
    return preprocessor.preparar(df)


def test_crear_modelos():
    """Test de creacion de modelos"""
    trainer = ModelTrainer()
    assert len(trainer.modelos) == 3
    assert 'RandomForest' in trainer.modelos
    assert 'GradientBoosting' in trainer.modelos
    assert 'LogisticRegression' in trainer.modelos


def test_dividir_datos(datos_entrenamiento):
    """Test de division de datos"""
    X, y = datos_entrenamiento
    trainer = ModelTrainer()
    
    X_train, X_test, y_train, y_test = trainer.dividir_datos(X, y)
    
    assert len(X_train) > len(X_test)
    assert len(X_train) + len(X_test) == len(X)


def test_entrenar_todos(datos_entrenamiento):
    """Test de entrenamiento de modelos"""
    X, y = datos_entrenamiento
    trainer = ModelTrainer()
    
    X_train, X_test, y_train, y_test = trainer.dividir_datos(X, y)
    resultados = trainer.entrenar_todos(X_train, y_train, X_test, y_test)
    
    assert len(resultados) == 3
    assert trainer.mejor_modelo is not None
    assert trainer.mejor_nombre is not None
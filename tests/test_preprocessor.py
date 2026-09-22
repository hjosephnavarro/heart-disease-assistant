import pytest
import pandas as pd
import numpy as np
from src.data.preprocessor import DataPreprocessor


@pytest.fixture
def datos_ejemplo():
    """Genera datos de ejemplo para tests"""
    np.random.seed(42)
    n = 100
    
    return pd.DataFrame({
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


def test_preparar_datos(datos_ejemplo):
    """Test del metodo preparar"""
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preparar(datos_ejemplo)
    
    assert X is not None
    assert y is not None
    assert len(X) == len(y)
    assert 'target' not in X.columns
    assert 'num' not in X.columns


def test_target_binario(datos_ejemplo):
    """Test de creacion de target binario"""
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preparar(datos_ejemplo)
    
    # y debe ser binario (0 o 1)
    assert set(y.unique()).issubset({0, 1})


def test_escalado(datos_ejemplo):
    """Test de escalado de caracteristicas"""
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preparar(datos_ejemplo)
    
    # Los datos escalados deben tener media cercana a 0
    for col in X.columns:
        assert abs(X[col].mean()) < 0.1
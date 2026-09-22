import pytest
import pandas as pd
import numpy as np
from src.analysis.demographics import DemographicAnalyzer


@pytest.fixture
def datos_demograficos():
    """Datos con distribucion conocida"""
    return pd.DataFrame({
        'age': [25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
        'sex': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1],  # 4 mujeres, 6 hombres
        'num': [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
    })


def test_analisis_sexo(datos_demograficos):
    """Test de analisis por sexo"""
    analyzer = DemographicAnalyzer(datos_demograficos)
    stats = analyzer.analisis_sexo()
    
    assert stats['total'] == 10
    assert stats['hombre'] == 6
    assert stats['mujer'] == 4
    assert stats['porcentaje_hombre'] == 60.0
    assert stats['porcentaje_mujer'] == 40.0


def test_analisis_edad(datos_demograficos):
    """Test de analisis de edad"""
    analyzer = DemographicAnalyzer(datos_demograficos)
    stats = analyzer.analisis_edad()
    
    assert stats['edad_minima'] == 25
    assert stats['edad_maxima'] == 70
    assert stats['edad_promedio'] == 47.5
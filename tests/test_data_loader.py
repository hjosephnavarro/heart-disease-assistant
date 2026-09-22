import pytest
import pandas as pd
from src.data.loader import DataLoader


def test_crear_datos_ejemplo():
    loader = DataLoader()
    df = loader.crear_datos_ejemplo(n_muestras=100)
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    assert 'age' in df.columns
    assert 'sex' in df.columns
    assert 'num' in df.columns


def test_cargar_datos_sinteticos():
    loader = DataLoader()
    df = loader.cargar()
    
    assert df is not None
    assert len(df) > 0
    assert 'target' not in df.columns  # target se crea despues
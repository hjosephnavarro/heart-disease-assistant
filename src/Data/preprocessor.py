import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Tuple
from src.utils.logger import logger


class DataPreprocessor:
    """
    Preprocesador de datos para el modelo
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = None
    
    def preparar(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara los datos para el modelado
        """
        logger.info("Iniciando preprocesamiento...")
        
        df = df.copy()
        
        # Crear target binario
        df['target'] = (df['num'] > 0).astype(int)
        
        # Eliminar nulos en columnas criticas
        columnas_criticas = ['ca', 'thal']
        existentes = [c for c in columnas_criticas if c in df.columns]
        if existentes:
            df = df.dropna(subset=existentes)
        
        logger.info(f"Datos tras limpieza: {df.shape[0]} filas")
        
        # Separar X e y
        X = df.drop(columns=['num', 'target'], errors='ignore')
        y = df['target']
        
        # Solo columnas numericas
        X = X.select_dtypes(include=[np.number])
        
        # Imputar faltantes
        X_imputed = self.imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=X.columns)
        
        # Escalar
        X_scaled = self.scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=X.columns)
        
        self.feature_names = list(X.columns)
        
        logger.success(f"Preprocesamiento completo: {X.shape}")
        return X, y
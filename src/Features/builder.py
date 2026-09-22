import pandas as pd
import numpy as np
from typing import Tuple, List
from src.utils.logger import logger


class FeatureBuilder:
    """
    Constructor de caracteristicas derivadas
    """
    
    def __init__(self):
        self.nuevas_features = []
    
    def crear_features_clinicas(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea caracteristicas derivadas con significado clinico
        """
        df = df.copy()
        
        # 1. Indice de masa corporal estimado (no tenemos peso/altura, pero podemos aproximar)
        # Ratio colesterol/edad como indicador de riesgo
        if 'chol' in df.columns and 'age' in df.columns:
            df['chol_age_ratio'] = df['chol'] / df['age']
            self.nuevas_features.append('chol_age_ratio')
        
        # 2. Reserva cardiaca (diferencia entre frecuencia maxima y esperada por edad)
        if 'thalach' in df.columns and 'age' in df.columns:
            frecuencia_esperada = 220 - df['age']
            df['reserva_cardiaca'] = df['thalach'] / frecuencia_esperada
            self.nuevas_features.append('reserva_cardiaca')
        
        # 3. Presion arterial elevada (categoria)
        if 'trestbps' in df.columns:
            df['presion_elevada'] = (df['trestbps'] >= 140).astype(int)
            self.nuevas_features.append('presion_elevada')
        
        # 4. Colesterol elevado
        if 'chol' in df.columns:
            df['colesterol_elevado'] = (df['chol'] >= 240).astype(int)
            self.nuevas_features.append('colesterol_elevado')
        
        # 5. Factor de riesgo combinado
        if all(col in df.columns for col in ['age', 'trestbps', 'chol']):
            df['factor_riesgo'] = (
                (df['age'] > 55).astype(int) +
                (df['trestbps'] > 140).astype(int) +
                (df['chol'] > 240).astype(int)
            )
            self.nuevas_features.append('factor_riesgo')
        
        logger.info(f"Caracteristicas creadas: {self.nuevas_features}")
        return df
    
    def seleccionar_features(
        self,
        df: pd.DataFrame,
        features: List[str] = None
    ) -> pd.DataFrame:
        """
        Selecciona un subconjunto de caracteristicas
        """
        if features is None:
            return df
        
        existentes = [f for f in features if f in df.columns]
        faltantes = set(features) - set(existentes)
        
        if faltantes:
            logger.warning(f"Caracteristicas no encontradas: {faltantes}")
        
        return df[existentes]
    
    def construir(self, df: pd.DataFrame, incluir_derivadas: bool = True) -> pd.DataFrame:
        """
        Pipeline completo de construccion de caracteristicas
        """
        if incluir_derivadas:
            df = self.crear_features_clinicas(df)
        
        return df
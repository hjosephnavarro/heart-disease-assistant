import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Any, Union
from src.utils.logger import logger
from config.settings import MODELS_DIR


class Predictor:
    """
    Realiza predicciones con modelos entrenados
    """
    
    def __init__(self, ruta_modelo: Path = None):
        self.modelo = None
        self.scaler = None
        self.features = None
        self.ruta_modelo = ruta_modelo or (MODELS_DIR / "modelo_heart_disease.pkl")
    
    def cargar_modelo(self, ruta: Path = None) -> None:
        """
        Carga un modelo previamente entrenado
        """
        ruta = ruta or self.ruta_modelo
        
        if not Path(ruta).exists():
            logger.error(f"Modelo no encontrado: {ruta}")
            return
        
        try:
            datos = joblib.load(ruta)
            self.modelo = datos['modelo']
            self.scaler = datos['scaler']
            self.features = datos['features']
            logger.success(f"Modelo cargado desde: {ruta}")
        except Exception as e:
            logger.error(f"Error al cargar modelo: {e}")
    
    def guardar_modelo(self, modelo: Any, scaler: Any, features: list, ruta: Path = None) -> None:
        """
        Guarda el modelo entrenado
        """
        ruta = ruta or self.ruta_modelo
        ruta.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            joblib.dump({
                'modelo': modelo,
                'scaler': scaler,
                'features': features
            }, ruta)
            logger.success(f"Modelo guardado en: {ruta}")
        except Exception as e:
            logger.error(f"Error al guardar modelo: {e}")
    
    def predecir(self, datos: Union[pd.DataFrame, np.ndarray]) -> Dict:
        """
        Realiza predicciones sobre nuevos datos
        """
        if self.modelo is None:
            logger.error("Primero debes cargar un modelo")
            return {}
        
        # Convertir a DataFrame si es necesario
        if isinstance(datos, np.ndarray):
            datos = pd.DataFrame(datos, columns=self.features)
        
        # Asegurar que tenga las columnas correctas
        datos = datos[self.features]
        
        # Escalar
        datos_scaled = self.scaler.transform(datos)
        
        # Predecir
        predicciones = self.modelo.predict(datos_scaled)
        
        # Probabilidades
        if hasattr(self.modelo, 'predict_proba'):
            probabilidades = self.modelo.predict_proba(datos_scaled)[:, 1]
        else:
            probabilidades = None
        
        resultado = {
            'predicciones': predicciones.tolist(),
            'probabilidades': probabilidades.tolist() if probabilidades is not None else None,
            'interpretacion': [
                'Con enfermedad' if p == 1 else 'Sin enfermedad'
                for p in predicciones
            ]
        }
        
        return resultado
    
    def predecir_paciente(self, datos_paciente: Dict) -> Dict:
        """
        Predice para un solo paciente
        """
        df = pd.DataFrame([datos_paciente])
        resultado = self.predecir(df)
        
        if resultado:
            return {
                'prediccion': resultado['predicciones'][0],
                'interpretacion': resultado['interpretacion'][0],
                'probabilidad': resultado['probabilidades'][0] if resultado['probabilidades'] else None
            }
        
        return {}
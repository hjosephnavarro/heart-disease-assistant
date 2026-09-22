import pandas as pd
from pathlib import Path
from typing import Optional
from src.utils.logger import logger
from src.utils.file_finder import FileFinder
from config.settings import DATASET_CONFIG, RAW_DATA_DIR


class DataLoader:
    """
    Cargador de datos para el asistente clinico
    """
    
    def __init__(self):
        self.config = DATASET_CONFIG
        self.features = self.config["nombres_columnas"][:-1]
        self.target = self.config["nombres_columnas"][-1]
    
    def cargar_desde_archivo(self, ruta: Optional[Path] = None) -> Optional[pd.DataFrame]:
        """
        Carga datos desde un archivo CSV
        """
        if ruta is None:
            finder = FileFinder(self.config["nombre"])
            ruta = finder.buscar()
        
        if ruta is None or not Path(ruta).exists():
            logger.error("No se pudo encontrar el archivo de datos")
            return None
        
        try:
            logger.info(f"Cargando datos desde: {ruta}")
            
            df = pd.read_csv(
                ruta,
                header=None,
                names=self.config["nombres_columnas"],
                na_values=self.config["valores_nulos"]
            )
            
            logger.success(f"Datos cargados: {df.shape[0]} filas x {df.shape[1]} columnas")
            return df
            
        except pd.errors.ParserError:
            logger.warning("Error de parsing, intentando con delimitador alternativo...")
            try:
                df = pd.read_csv(
                    ruta,
                    header=None,
                    names=self.config["nombres_columnas"],
                    na_values=self.config["valores_nulos"],
                    delimiter=r'\s+'
                )
                logger.success(f"Datos cargados: {df.shape[0]} filas x {df.shape[1]} columnas")
                return df
            except Exception as e:
                logger.error(f"Error al cargar datos: {e}")
                return None
                
        except Exception as e:
            logger.error(f"Error inesperado: {e}")
            return None
    
    def crear_datos_ejemplo(self, n_muestras: int = 300) -> pd.DataFrame:
        """
        Crea datos sinteticos para pruebas
        """
        import numpy as np
        np.random.seed(42)
        
        logger.info(f"Creando {n_muestras} muestras sinteticas...")
        
        data = {
            'age': np.random.randint(29, 78, n_muestras),
            'sex': np.random.choice([0, 1], n_muestras, p=[0.68, 0.32]),
            'cp': np.random.choice([0, 1, 2, 3], n_muestras),
            'trestbps': np.random.randint(94, 200, n_muestras),
            'chol': np.random.randint(126, 400, n_muestras),
            'fbs': np.random.choice([0, 1], n_muestras, p=[0.85, 0.15]),
            'restecg': np.random.choice([0, 1, 2], n_muestras),
            'thalach': np.random.randint(71, 202, n_muestras),
            'exang': np.random.choice([0, 1], n_muestras),
            'oldpeak': np.round(np.random.uniform(0, 6.2, n_muestras), 1),
            'slope': np.random.choice([1, 2, 3], n_muestras),
            'ca': np.random.choice([0, 1, 2, 3], n_muestras, p=[0.6, 0.2, 0.15, 0.05]),
            'thal': np.random.choice([3, 6, 7], n_muestras, p=[0.3, 0.4, 0.3])
        }
        
        df = pd.DataFrame(data)
        
        # Generar target basado en reglas medicas simuladas
        df['num'] = 0
        df.loc[(df['age'] > 60) & (df['thalach'] < 150) & (df['oldpeak'] > 1.5), 'num'] = 1
        df.loc[(df['cp'] == 3) & (df['exang'] == 1) & (df['ca'] > 0), 'num'] = 2
        
        # Guardar en data/raw
        ruta_guardado = RAW_DATA_DIR / self.config["nombre"]
        df.to_csv(ruta_guardado, header=False, index=False)
        logger.success(f"Datos sinteticos guardados en: {ruta_guardado}")
        
        return df
    
    def cargar(self, ruta: Optional[Path] = None) -> pd.DataFrame:
        """
        Carga datos, con fallback a datos sinteticos
        """
        df = self.cargar_desde_archivo(ruta)
        
        if df is None:
            logger.warning("No se pudieron cargar datos reales, usando datos sinteticos")
            df = self.crear_datos_ejemplo()
        
        return df
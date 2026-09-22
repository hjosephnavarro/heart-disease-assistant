import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.utils.logger import logger
from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.analysis.demographics import DemographicAnalyzer
from src.visualization.eda_plots import EDAPlots
from src.visualization.model_plots import ModelPlots
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.models.predictor import Predictor


class AsistenteClinico:
    """
    Asistente clinico unificado
    """
    
    def __init__(self):
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.trainer = None
        self.preprocessor = DataPreprocessor()
        self.resultados = None
    
    def cargar_datos(self, ruta=None):
        """Carga los datos"""
        logger.info("=" * 60)
        logger.info(" PASO 1: CARGA DE DATOS")
        logger.info("=" * 60)
        
        loader = DataLoader()
        self.df = loader.cargar(ruta)
        return self.df
    
    def analisis_demografico(self):
        """Realiza analisis demografico"""
        logger.info("=" * 60)
        logger.info(" PASO 2: ANALISIS DEMOGRAFICO")
        logger.info("=" * 60)
        
        analyzer = DemographicAnalyzer(self.df)
        analyzer.reporte_completo()
        return analyzer
    
    def visualizaciones(self):
        """Genera visualizaciones"""
        logger.info("=" * 60)
        logger.info(" PASO 3: VISUALIZACIONES EXPLORATORIAS")
        logger.info("=" * 60)
        
        plots = EDAPlots(self.df)
        plots.generar_todos()
    
    def preprocesar(self):
        """Preprocesa los datos"""
        logger.info("=" * 60)
        logger.info(" PASO 4: PREPROCESAMIENTO")
        logger.info("=" * 60)
        
        self.X, self.y = self.preprocessor.preparar(self.df)
        return self.X, self.y
    
    def entrenar(self):
        """Entrena los modelos"""
        logger.info("=" * 60)
        logger.info(" PASO 5: ENTRENAMIENTO")
        logger.info("=" * 60)
        
        self.trainer = ModelTrainer()
        self.X_train, self.X_test, self.y_train, self.y_test = \
            self.trainer.dividir_datos(self.X, self.y)
        
        self.resultados = self.trainer.entrenar_todos(
            self.X_train, self.y_train,
            self.X_test, self.y_test
        )
    
    def evaluar(self):
        """Evalua el mejor modelo"""
        logger.info("=" * 60)
        logger.info(" PASO 6: EVALUACION")
        logger.info("=" * 60)
        
        evaluator = ModelEvaluator(
            self.trainer.mejor_modelo,
            self.trainer.mejor_nombre
        )
        evaluator.evaluacion_completa(self.X_test, self.y_test)
        
        # Visualizaciones del modelo
        model_plots = ModelPlots()
        model_plots.generar_todos(
            self.trainer.mejor_modelo,
            self.X_test,
            self.y_test,
            self.trainer.mejor_nombre,
            self.resultados
        )
    
    def guardar(self, nombre='modelo_heart_disease.pkl'):
        """Guarda el modelo entrenado"""
        logger.info("=" * 60)
        logger.info(" PASO 7: GUARDADO DEL MODELO")
        logger.info("=" * 60)
        
        predictor = Predictor()
        predictor.guardar_modelo(
            self.trainer.mejor_modelo,
            self.preprocessor.scaler,
            list(self.X.columns),
            Path(nombre)
        )
    
    def ejecutar(self, ruta=None, guardar=True, nombre_modelo='modelo_heart_disease.pkl'):
        """Ejecuta el pipeline completo"""
        logger.info("\n" + "=" * 60)
        logger.info(" ASISTENTE DE ANALISIS CLINICO")
        logger.info("=" * 60)
        
        try:
            self.cargar_datos(ruta)
            
            if self.df is None:
                logger.error("No se pudieron cargar los datos")
                return 1
            
            self.analisis_demografico()
            self.visualizaciones()
            self.preprocesar()
            self.entrenar()
            self.evaluar()
            
            if guardar:
                self.guardar(nombre_modelo)
            
            logger.success("\n" + "=" * 60)
            logger.success(" PROCESO COMPLETADO EXITOSAMENTE")
            logger.success("=" * 60)
            
            return 0
            
        except Exception as e:
            logger.exception(f"Error en la ejecucion: {e}")
            return 1


def main():
    """Funcion principal con argumentos de linea de comandos"""
    parser = argparse.ArgumentParser(
        description="Asistente de analisis clinico para enfermedades cardiacas",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python main.py
  python main.py --ruta data/raw/processed.cleveland.data
  python main.py --no-guardar
  python main.py --modelo mi_modelo.pkl
        """
    )
    
    parser.add_argument(
        '--ruta', '-r',
        type=str,
        default=None,
        help='Ruta al archivo de datos (opcional, se busca automaticamente)'
    )
    
    parser.add_argument(
        '--no-guardar',
        action='store_true',
        help='No guardar el modelo entrenado'
    )
    
    parser.add_argument(
        '--modelo', '-m',
        type=str,
        default='modelo_heart_disease.pkl',
        help='Nombre del archivo del modelo (default: modelo_heart_disease.pkl)'
    )
    
    args = parser.parse_args()
    
    asistente = AsistenteClinico()
    return asistente.ejecutar(
        ruta=args.ruta,
        guardar=not args.no_guardar,
        nombre_modelo=args.modelo
    )


if __name__ == "__main__":
    sys.exit(main())
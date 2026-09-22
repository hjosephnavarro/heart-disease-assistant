import sys
import argparse
from pathlib import Path

# Agregar directorio raiz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import logger
from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.models.predictor import Predictor


def main():
    parser = argparse.ArgumentParser(
        description="Entrena el modelo de prediccion de enfermedades cardiacas"
    )
    parser.add_argument(
        '--ruta', '-r',
        type=str,
        default=None,
        help='Ruta al archivo de datos'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='modelo_heart_disease.pkl',
        help='Nombre del archivo de salida del modelo'
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Proporcion de datos para prueba (default: 0.2)'
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info(" ENTRENAMIENTO DE MODELO")
    logger.info("=" * 60)
    
    # Cargar datos
    loader = DataLoader()
    df = loader.cargar(args.ruta)
    
    if df is None:
        logger.error("No se pudieron cargar los datos")
        return 1
    
    # Preprocesar
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preparar(df)
    
    # Entrenar
    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test = trainer.dividir_datos(X, y)
    trainer.entrenar_todos(X_train, y_train, X_test, y_test)
    
    # Evaluar
    evaluator = ModelEvaluator(trainer.mejor_modelo, trainer.mejor_nombre)
    evaluator.evaluacion_completa(X_test, y_test)
    
    # Guardar
    predictor = Predictor()
    predictor.guardar_modelo(
        trainer.mejor_modelo,
        preprocessor.scaler,
        list(X.columns),
        Path(args.output)
    )
    
    logger.success(f"Modelo guardado exitosamente: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
import sys
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import logger
from src.models.predictor import Predictor


def main():
    parser = argparse.ArgumentParser(
        description="Realiza predicciones con el modelo entrenado"
    )
    parser.add_argument(
        '--modelo', '-m',
        type=str,
        default='modelo_heart_disease.pkl',
        help='Ruta al modelo entrenado'
    )
    parser.add_argument(
        '--datos', '-d',
        type=str,
        required=True,
        help='Ruta al archivo CSV o JSON con los datos del paciente'
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info(" PREDICCION")
    logger.info("=" * 60)
    
    # Cargar modelo
    predictor = Predictor(Path(args.modelo))
    predictor.cargar_modelo()
    
    if predictor.modelo is None:
        logger.error("No se pudo cargar el modelo")
        return 1
    
    # Cargar datos
    ruta = Path(args.datos)
    
    if ruta.suffix == '.json':
        import json
        import pandas as pd
        with open(ruta, 'r') as f:
            datos = json.load(f)
        df = pd.DataFrame([datos] if isinstance(datos, dict) else datos)
    elif ruta.suffix == '.csv':
        import pandas as pd
        df = pd.read_csv(ruta)
    else:
        logger.error(f"Formato no soportado: {ruta.suffix}")
        return 1
    
    # Predecir
    resultados = predictor.predecir(df)
    
    # Mostrar resultados
    print("\n" + "=" * 60)
    print(" RESULTADOS DE PREDICCION")
    print("=" * 60)
    
    for i, (pred, interp) in enumerate(zip(
        resultados['predicciones'],
        resultados['interpretacion']
    )):
        prob = resultados['probabilidades'][i] if resultados['probabilidades'] else None
        print(f"\nPaciente {i+1}:")
        print(f"  Prediccion: {interp}")
        if prob is not None:
            print(f"  Probabilidad: {prob:.3f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
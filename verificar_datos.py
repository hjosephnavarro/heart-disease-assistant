import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data.loader import DataLoader
from src.data.validator import DataValidator
from src.analysis.demographics import DemographicAnalyzer
from config.settings import DATASET_INFO


def main():
    print("\n" + "=" * 60)
    print(" VERIFICACION DEL DATASET - UCI HEART DISEASE (CLEVELAND)")
    print("=" * 60)
    
    # 1. Cargar datos
    print("\n[PASO 1] Cargando datos...")
    loader = DataLoader()
    df = loader.cargar()
    
    if df is None:
        print("ERROR: No se pudieron cargar los datos")
        return 1
    
    print(f"OK: {len(df)} filas x {len(df.columns)} columnas")
    
    # 2. Validar datos
    print("\n[PASO 2] Validando datos contra documentacion oficial...")
    validator = DataValidator(df)
    validator.imprimir_reporte()
    
    # 3. Analisis demografico
    print("\n[PASO 3] Analisis demografico...")
    analyzer = DemographicAnalyzer(df)
    analyzer.mostrar_reporte_sexo()
    analyzer.mostrar_reporte_edad()
    
    # 4. Verificacion final
    print("\n" + "=" * 60)
    print(" VERIFICACION FINAL")
    print("=" * 60)
    
    stats_sexo = analyzer.analisis_sexo()
    
    checks = [
        ("Total de muestras == 303", len(df) == 303),
        ("Hombres == 206", stats_sexo.get('hombre') == 206),
        ("Mujeres == 97", stats_sexo.get('mujer') == 97),
    ]
    
    todos_ok = True
    for nombre, resultado in checks:
        estado = "OK" if resultado else "FALLO"
        print(f"  [{estado}] {nombre}")
        if not resultado:
            todos_ok = False
    
    print("\n" + "=" * 60)
    if todos_ok:
        print(" RESULTADO: TODAS LAS VERIFICACIONES PASARON")
    else:
        print(" RESULTADO: ALGUNAS VERIFICACIONES FALLARON")
        print(" Verifica que estas usando 'processed.cleveland.data'")
        print(" y que el archivo esta en data/raw/")
    print("=" * 60 + "\n")
    
    return 0 if todos_ok else 1


if __name__ == "__main__":
    sys.exit(main())
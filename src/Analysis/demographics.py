import pandas as pd
from typing import Dict, Any
from src.utils.logger import logger
from config.settings import SEX_MAPPING


class DemographicAnalyzer:
    """
    Analiza caracteristicas demograficas del dataset
    
    Datos oficiales del dataset de Cleveland (UCI):
    - Total: 303 pacientes
    - Hombres: 206 (68.0%)
    - Mujeres: 97 (32.0%)
    """
    
    # Valores oficiales del dataset de Cleveland
    VALORES_OFICIALES = {
        'total': 303,
        'hombres': 206,
        'mujeres': 97
    }
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def analisis_sexo(self) -> Dict[str, Any]:
        """
        Analiza la distribucion por sexo
        """
        if 'sex' not in self.df.columns:
            logger.warning("Columna 'sex' no encontrada")
            return {}
        
        conteo = self.df['sex'].value_counts().to_dict()
        total = len(self.df)
        
        resultado = {
            'total': total,
            'hombre': conteo.get(1, 0),
            'mujer': conteo.get(0, 0),
            'porcentaje_hombre': (conteo.get(1, 0) / total) * 100 if total > 0 else 0,
            'porcentaje_mujer': (conteo.get(0, 0) / total) * 100 if total > 0 else 0
        }
        
        return resultado
    
    def mostrar_reporte_sexo(self) -> None:
        """
        Muestra un reporte formateado del analisis por sexo
        """
        stats = self.analisis_sexo()
        
        if not stats:
            return
        
        print("\n" + "=" * 60)
        print(" ANALISIS DEMOGRAFICO POR SEXO")
        print("=" * 60)
        print(f"\n Total de pacientes: {stats['total']}")
        print(f"\n Hombres: {stats['hombre']} ({stats['porcentaje_hombre']:.1f}%)")
        print(f" Mujeres: {stats['mujer']} ({stats['porcentaje_mujer']:.1f}%)")
        
        # Comparacion con datos oficiales
        print(f"\n Comparacion con datos oficiales (UCI Cleveland):")
        print(f"   Total esperado: {self.VALORES_OFICIALES['total']} "
              f"-> {'OK' if stats['total'] == self.VALORES_OFICIALES['total'] else 'DIFERENTE'}")
        print(f"   Hombres esperados: {self.VALORES_OFICIALES['hombres']} "
              f"-> {'OK' if stats['hombre'] == self.VALORES_OFICIALES['hombres'] else 'DIFERENTE'}")
        print(f"   Mujeres esperadas: {self.VALORES_OFICIALES['mujeres']} "
              f"-> {'OK' if stats['mujer'] == self.VALORES_OFICIALES['mujeres'] else 'DIFERENTE'}")
        
        # Analisis por enfermedad
        if 'num' in self.df.columns:
            print("\n" + "-" * 60)
            print(" Distribucion por sexo y enfermedad")
            print("-" * 60)
            
            df_temp = self.df.copy()
            df_temp['tiene_enfermedad'] = (df_temp['num'] > 0).astype(int)
            
            for sexo_val, sexo_nombre in SEX_MAPPING.items():
                subset = df_temp[df_temp['sex'] == sexo_val]
                if len(subset) > 0:
                    con_enf = (subset['tiene_enfermedad'] == 1).sum()
                    sin_enf = (subset['tiene_enfermedad'] == 0).sum()
                    pct_enf = (con_enf / len(subset)) * 100
                    
                    print(f"\n {sexo_nombre}s (n={len(subset)}):")
                    print(f"   - Con enfermedad: {con_enf} ({pct_enf:.1f}%)")
                    print(f"   - Sin enfermedad: {sin_enf} ({100-pct_enf:.1f}%)")
        
        print("\n" + "=" * 60)
    
    def analisis_edad(self) -> Dict[str, Any]:
        """
        Analiza la distribucion por edad
        """
        if 'age' not in self.df.columns:
            return {}
        
        edad = self.df['age'].dropna()
        
        if len(edad) == 0:
            return {}
        
        return {
            'edad_minima': int(edad.min()),
            'edad_maxima': int(edad.max()),
            'edad_promedio': round(edad.mean(), 1),
            'edad_mediana': int(edad.median()),
            'desviacion_estandar': round(edad.std(), 1)
        }
    
    def mostrar_reporte_edad(self) -> None:
        """
        Muestra reporte de edad
        """
        stats = self.analisis_edad()
        if not stats:
            return
        
        print("\n" + "=" * 60)
        print(" ANALISIS DE EDAD")
        print("=" * 60)
        print(f"\n Rango de edad: {stats['edad_minima']} - {stats['edad_maxima']} anos")
        print(f" Edad promedio: {stats['edad_promedio']} anos")
        print(f" Edad mediana: {stats['edad_mediana']} anos")
        print(f" Desviacion estandar: {stats['desviacion_estandar']}")
        print("=" * 60)
    
    def reporte_completo(self) -> None:
        """
        Genera reporte demografico completo
        """
        self.mostrar_reporte_sexo()
        self.mostrar_reporte_edad()
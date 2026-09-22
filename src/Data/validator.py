import pandas as pd
from typing import Dict, List
from src.utils.logger import logger
from config.settings import DATASET_CONFIG, DATASET_INFO


class DataValidator:
    """
    Validador de integridad y calidad de datos
    """
    
    # Rangos esperados para cada caracteristica
    RANGOS_VALIDOS = {
        'age': (0, 120),
        'sex': (0, 1),
        'cp': (0, 3),
        'trestbps': (50, 250),
        'chol': (100, 600),
        'fbs': (0, 1),
        'restecg': (0, 2),
        'thalach': (50, 250),
        'exang': (0, 1),
        'oldpeak': (0, 10),
        'slope': (1, 3),
        'ca': (0, 4),
        'thal': (0, 7),
        'num': (0, 4)
    }
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.columnas_esperadas = DATASET_CONFIG["nombres_columnas"]
        self.errores = []
        self.advertencias = []
    
    def validar_columnas(self) -> bool:
        """
        Verifica que existan todas las columnas esperadas
        """
        columnas_actuales = set(self.df.columns)
        columnas_esperadas = set(self.columnas_esperadas)
        
        faltantes = columnas_esperadas - columnas_actuales
        extras = columnas_actuales - columnas_esperadas
        
        if faltantes:
            self.errores.append(f"Columnas faltantes: {faltantes}")
            return False
        
        if extras:
            self.advertencias.append(f"Columnas extras: {extras}")
        
        return True
    
    def validar_valores_nulos(self) -> Dict[str, int]:
        """
        Reporta valores nulos por columna
        """
        nulos = self.df.isnull().sum().to_dict()
        nulos = {k: v for k, v in nulos.items() if v > 0}
        
        if nulos:
            logger.warning(f"Valores nulos encontrados: {nulos}")
        
        return nulos
    
    def validar_valores_centinela(self) -> Dict[str, int]:
        """
        Detecta valores centinela (-9) que indican datos faltantes.
        
        En el dataset original de UCI, los valores faltantes en el archivo
        'processed.cleveland.data' estan marcados con -9.0 en lugar de '?'.
        Es CRITICO detectarlos para no entrenar el modelo con datos falsos.
        """
        centinelas = {}
        
        for columna in self.df.columns:
            if pd.api.types.is_numeric_dtype(self.df[columna]):
                count = (self.df[columna] == -9).sum()
                if count > 0:
                    centinelas[columna] = int(count)
        
        if centinelas:
            logger.warning(
                f"Valores centinela (-9) encontrados: {centinelas}. "
                "Estos representan datos faltantes y deben tratarse como NaN."
            )
        
        return centinelas
    
    def validar_rangos(self) -> List[str]:
        """
        Verifica que los valores esten en rangos validos
        """
        problemas = []
        
        for columna, (minimo, maximo) in self.RANGOS_VALIDOS.items():
            if columna not in self.df.columns:
                continue
            
            # Excluir valores nulos y centinelas para la validacion
            datos_validos = self.df[columna].dropna()
            datos_validos = datos_validos[datos_validos != -9]
            
            if len(datos_validos) == 0:
                continue
            
            fuera_rango = datos_validos[
                (datos_validos < minimo) | (datos_validos > maximo)
            ]
            
            if len(fuera_rango) > 0:
                problemas.append(
                    f"{columna}: {len(fuera_rango)} valores fuera de rango "
                    f"[{minimo}, {maximo}]"
                )
        
        return problemas
    
    def validar_duplicados(self) -> int:
        """
        Verifica duplicados en el dataset
        """
        duplicados = self.df.duplicated().sum()
        
        if duplicados > 0:
            logger.warning(f"Registros duplicados: {duplicados}")
        
        return int(duplicados)
    
    def validar_tipos(self) -> List[str]:
        """
        Verifica que los tipos de datos sean correctos
        """
        problemas = []
        
        for columna in self.columnas_esperadas:
            if columna in self.df.columns:
                if not pd.api.types.is_numeric_dtype(self.df[columna]):
                    problemas.append(f"{columna}: tipo no numerico")
        
        return problemas
    
    def validar_distribucion_esperada(self) -> Dict:
        """
        Compara la distribucion del target con la documentacion oficial de UCI
        """
        if 'num' not in self.df.columns:
            return {}
        
        distribucion_actual = self.df['num'].value_counts().sort_index().to_dict()
        distribucion_esperada = DATASET_INFO['distribucion_esperada']
        
        comparacion = {}
        for key, esperado in distribucion_esperada.items():
            num_value = int(key.replace('num_', ''))
            actual = distribucion_actual.get(num_value, 0)
            comparacion[f'num_{num_value}'] = {
                'actual': actual,
                'esperado': esperado,
                'coincide': actual == esperado
            }
        
        return comparacion
    
    def validar_total_muestras(self) -> Dict:
        """
        Verifica que el total de muestras coincida con la documentacion
        """
        total_actual = len(self.df)
        total_esperado = DATASET_INFO['total_muestras']
        
        return {
            'actual': total_actual,
            'esperado': total_esperado,
            'coincide': total_actual == total_esperado
        }
    
    def reporte_completo(self) -> Dict:
        """
        Ejecuta todas las validaciones y genera reporte
        """
        logger.info("Iniciando validacion de datos...")
        
        reporte = {
            'total_filas': len(self.df),
            'total_columnas': len(self.df.columns),
            'columnas_validas': self.validar_columnas(),
            'valores_nulos': self.validar_valores_nulos(),
            'valores_centinela': self.validar_valores_centinela(),
            'problemas_rango': self.validar_rangos(),
            'duplicados': self.validar_duplicados(),
            'problemas_tipo': self.validar_tipos(),
            'total_muestras': self.validar_total_muestras(),
            'distribucion_target': self.validar_distribucion_esperada()
        }
        
        logger.info(f"Validacion completa")
        return reporte
    
    def imprimir_reporte(self) -> None:
        """
        Imprime un reporte formateado en consola
        """
        reporte = self.reporte_completo()
        
        print("\n" + "=" * 60)
        print(" VALIDACION DEL DATASET")
        print("=" * 60)
        
        # Total de muestras
        tm = reporte['total_muestras']
        estado = "OK" if tm['coincide'] else "DIFERENTE"
        print(f"\n[1] Total de muestras: {tm['actual']}")
        print(f"    Esperado: {tm['esperado']} -> {estado}")
        
        # Valores centinela
        centinelas = reporte['valores_centinela']
        if centinelas:
            print(f"\n[2] Valores centinela (-9) encontrados:")
            for col, count in centinelas.items():
                print(f"    - {col}: {count} valores")
        else:
            print(f"\n[2] Sin valores centinela (-9)")
        
        # Valores nulos
        nulos = reporte['valores_nulos']
        if nulos:
            print(f"\n[3] Valores nulos (NaN):")
            for col, count in nulos.items():
                print(f"    - {col}: {count} valores")
        else:
            print(f"\n[3] Sin valores nulos (NaN)")
        
        # Distribucion del target
        dist = reporte['distribucion_target']
        if dist:
            print(f"\n[4] Distribucion del target (num):")
            for key, info in dist.items():
                estado = "OK" if info['coincide'] else "DIFERENTE"
                print(f"    {key}: {info['actual']} (esperado: {info['esperado']}) -> {estado}")
        
        # Problemas de rango
        if reporte['problemas_rango']:
            print(f"\n[5] Problemas de rango:")
            for problema in reporte['problemas_rango']:
                print(f"    - {problema}")
        
        # Duplicados
        print(f"\n[6] Duplicados: {reporte['duplicados']}")
        
        print("\n" + "=" * 60)
    
    def es_valido(self) -> bool:
        """
        Retorna True si los datos pasan las validaciones criticas
        """
        self.validar_columnas()
        return len(self.errores) == 0
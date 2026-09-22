import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils.logger import logger
from config.settings import FIGURES_DIR


class EDAPlots:
    """
    Graficos de analisis exploratorio
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def distribucion_sexo(self, guardar: bool = True) -> None:
        """
        Grafico de distribucion por sexo (barras + pastel)
        """
        if 'sex' not in self.df.columns:
            logger.warning("Columna 'sex' no encontrada")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Conteo
        conteo = self.df['sex'].map({0: 'Mujer', 1: 'Hombre'}).value_counts()
        
        # Grafico de barras
        colores = ['#4A90E2' if x == 'Hombre' else '#FF6B9D' for x in conteo.index]
        axes[0].bar(conteo.index, conteo.values, color=colores, edgecolor='white', linewidth=2)
        axes[0].set_title('Distribucion por Sexo', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Cantidad')
        axes[0].grid(alpha=0.3, axis='y')
        
        for i, v in enumerate(conteo.values):
            axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold', fontsize=12)
        
        # Grafico de pastel
        axes[1].pie(
            conteo.values,
            labels=conteo.index,
            autopct='%1.1f%%',
            colors=colores,
            startangle=90,
            textprops={'fontsize': 12, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}
        )
        axes[1].set_title('Porcentaje por Sexo', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if guardar:
            ruta = FIGURES_DIR / 'distribucion_sexo.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Grafico guardado: {ruta}")
        
        plt.close()
    
    def distribucion_edad_por_sexo(self, guardar: bool = True) -> None:
        """
        Histograma de edad separado por sexo
        """
        if 'age' not in self.df.columns or 'sex' not in self.df.columns:
            logger.warning("Columnas 'age' o 'sex' no encontradas")
            return
        
        plt.figure(figsize=(10, 6))
        
        for sexo, color, nombre in [(0, '#FF6B9D', 'Mujer'), (1, '#4A90E2', 'Hombre')]:
            subset = self.df[self.df['sex'] == sexo]
            if len(subset) > 0:
                plt.hist(
                    subset['age'],
                    bins=20,
                    alpha=0.6,
                    color=color,
                    label=f'{nombre} (n={len(subset)})',
                    edgecolor='white'
                )
        
        plt.title('Distribucion de Edad por Sexo', fontsize=14, fontweight='bold')
        plt.xlabel('Edad')
        plt.ylabel('Frecuencia')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if guardar:
            ruta = FIGURES_DIR / 'edad_por_sexo.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Grafico guardado: {ruta}")
        
        plt.close()
    
    def enfermedad_por_sexo(self, guardar: bool = True) -> None:
        """
        Analisis de enfermedad por sexo (conteo + porcentaje)
        """
        if 'num' not in self.df.columns or 'sex' not in self.df.columns:
            logger.warning("Columnas 'num' o 'sex' no encontradas")
            return
        
        # Crear copia con columnas calculadas
        df = self.df.copy()
        df['tiene_enfermedad'] = df['num'].apply(lambda x: 'Con Enfermedad' if x > 0 else 'Sin Enfermedad')
        df['sexo_nombre'] = df['sex'].map({0: 'Mujer', 1: 'Hombre'})
        
        # Verificar que tenemos ambas categorias
        logger.info(f"Valores unicos en 'sexo_nombre': {df['sexo_nombre'].unique()}")
        logger.info(f"Valores unicos en 'tiene_enfermedad': {df['tiene_enfermedad'].unique()}")
        
        # Crear figura con 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # ---- Grafico 1: Conteo absoluto ----
        try:
            sns.countplot(
                data=df,
                x='sexo_nombre',
                hue='tiene_enfermedad',
                order=['Mujer', 'Hombre'],
                hue_order=['Sin Enfermedad', 'Con Enfermedad'],
                palette={'Sin Enfermedad': '#95E1D3', 'Con Enfermedad': '#F38181'},
                ax=axes[0]
            )
            axes[0].set_title('Enfermedad Cardiaca por Sexo (Conteo)', 
                            fontsize=13, fontweight='bold')
            axes[0].set_xlabel('Sexo')
            axes[0].set_ylabel('Cantidad')
            axes[0].legend(title='Estado', loc='upper right')
            axes[0].grid(alpha=0.3, axis='y')
            
            # Agregar etiquetas con los valores encima de cada barra
            for container in axes[0].containers:
                axes[0].bar_label(container, fontsize=10, fontweight='bold')
        
        except Exception as e:
            logger.error(f"Error en grafico de conteo: {e}")
            axes[0].text(0.5, 0.5, f'Error: {e}', ha='center', va='center', 
                        transform=axes[0].transAxes)
        
        # ---- Grafico 2: Porcentaje (normalizado) ----
        try:
            # Crear tabla de contingencia con porcentajes
            tabla = pd.crosstab(df['sexo_nombre'], df['tiene_enfermedad'])
            
            # Verificar que la tabla tiene datos
            if tabla.empty:
                logger.error("La tabla de contingencia esta vacia")
                axes[1].text(0.5, 0.5, 'Sin datos para graficar', 
                            ha='center', va='center', transform=axes[1].transAxes)
            else:
                # Convertir a porcentajes por fila
                tabla_pct = tabla.div(tabla.sum(axis=1), axis=0) * 100
                
                # Ordenar columnas para consistencia
                if 'Sin Enfermedad' in tabla_pct.columns and 'Con Enfermedad' in tabla_pct.columns:
                    tabla_pct = tabla_pct[['Sin Enfermedad', 'Con Enfermedad']]
                
                # Graficar barras apiladas
                tabla_pct.plot(
                    kind='bar',
                    stacked=True,
                    color=['#95E1D3', '#F38181'],
                    ax=axes[1],
                    edgecolor='white',
                    linewidth=1.5,
                    width=0.6
                )
                axes[1].set_title('Porcentaje de Enfermedad por Sexo', 
                                fontsize=13, fontweight='bold')
                axes[1].set_xlabel('Sexo')
                axes[1].set_ylabel('Porcentaje (%)')
                axes[1].legend(title='Estado', loc='center left', bbox_to_anchor=(1, 0.5))
                axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
                axes[1].grid(alpha=0.3, axis='y')
                axes[1].set_ylim(0, 100)
                
                # Agregar etiquetas de porcentaje dentro de las barras
                for i, sexo in enumerate(tabla_pct.index):
                    acumulado = 0
                    for estado in tabla_pct.columns:
                        valor = tabla_pct.loc[sexo, estado]
                        if valor > 3:
                            axes[1].text(
                                i, acumulado + valor/2,
                                f'{valor:.1f}%',
                                ha='center', va='center',
                                fontsize=11, fontweight='bold', color='white'
                            )
                        acumulado += valor
        
        except Exception as e:
            logger.error(f"Error en grafico de porcentaje: {e}")
            axes[1].text(0.5, 0.5, f'Error: {e}', ha='center', va='center',
                        transform=axes[1].transAxes)
        
        plt.tight_layout()
        
        if guardar:
            ruta = FIGURES_DIR / 'enfermedad_por_sexo.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Grafico guardado: {ruta}")
        
        plt.close()
    
    def generar_todos(self) -> None:
        """
        Genera todos los graficos
        """
        logger.info("Generando visualizaciones exploratorias...")
        self.distribucion_sexo()
        self.distribucion_edad_por_sexo()
        self.enfermedad_por_sexo()
        logger.success("Visualizaciones completadas")
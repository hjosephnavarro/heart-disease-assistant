import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from typing import Any, List
from src.utils.logger import logger
from config.settings import FIGURES_DIR


class ModelPlots:
    """
    Graficos relacionados con el rendimiento del modelo
    """
    
    def __init__(self):
        self.figures_dir = FIGURES_DIR
    
    def curva_roc(
        self,
        modelo: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        nombre: str = "Modelo",
        guardar: bool = True
    ) -> None:
        """
        Grafica la curva ROC
        """
        if not hasattr(modelo, 'predict_proba'):
            logger.warning(f"{nombre} no soporta predict_proba")
            return
        
        y_proba = modelo.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='#4A90E2', lw=2,
                 label=f'ROC (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Tasa de Falsos Positivos')
        plt.ylabel('Tasa de Verdaderos Positivos')
        plt.title(f'Curva ROC - {nombre}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if guardar:
            ruta = self.figures_dir / f'roc_{nombre.lower()}.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Curva ROC guardada: {ruta}")
        
        plt.close()
    
    def comparar_modelos(
        self,
        resultados: dict,
        guardar: bool = True
    ) -> None:
        """
        Compara el rendimiento de multiples modelos
        """
        nombres = list(resultados.keys())
        accuracies = [resultados[n]['accuracy'] for n in nombres]
        cv_means = [resultados[n]['cv_mean'] for n in nombres]
        
        x = np.arange(len(nombres))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars1 = ax.bar(x - width/2, accuracies, width, label='Test Accuracy',
                       color='#4A90E2')
        bars2 = ax.bar(x + width/2, cv_means, width, label='CV Mean',
                       color='#F38181')
        
        ax.set_ylabel('Accuracy')
        ax.set_title('Comparacion de Modelos', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(nombres)
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
        
        # Etiquetas en las barras
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if guardar:
            ruta = self.figures_dir / 'comparacion_modelos.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Comparacion guardada: {ruta}")
        
        plt.close()
    
    def distribucion_probabilidades(
        self,
        modelo: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        nombre: str = "Modelo",
        guardar: bool = True
    ) -> None:
        """
        Distribucion de probabilidades predichas por clase
        """
        if not hasattr(modelo, 'predict_proba'):
            return
        
        y_proba = modelo.predict_proba(X_test)[:, 1]
        
        plt.figure(figsize=(10, 6))
        
        for clase, color, label in [(0, '#95E1D3', 'Sin Enfermedad'),
                                     (1, '#F38181', 'Con Enfermedad')]:
            mask = y_test == clase
            plt.hist(y_proba[mask], bins=25, alpha=0.6,
                     color=color, label=label, edgecolor='black')
        
        plt.axvline(x=0.5, color='red', linestyle='--', label='Umbral (0.5)')
        plt.xlabel('Probabilidad Predicha')
        plt.ylabel('Frecuencia')
        plt.title(f'Distribucion de Probabilidades - {nombre}',
                  fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if guardar:
            ruta = self.figures_dir / f'probabilidades_{nombre.lower()}.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Distribucion guardada: {ruta}")
        
        plt.close()
    
    def generar_todos(
        self,
        modelo: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        nombre: str,
        resultados: dict = None
    ) -> None:
        """
        Genera todos los graficos del modelo
        """
        logger.info("Generando visualizaciones del modelo...")
        self.curva_roc(modelo, X_test, y_test, nombre)
        self.distribucion_probabilidades(modelo, X_test, y_test, nombre)
        
        if resultados:
            self.comparar_modelos(resultados)
        
        logger.success("Visualizaciones del modelo completadas")
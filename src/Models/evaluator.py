import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from typing import Any
from src.utils.logger import logger
from config.settings import FIGURES_DIR


class ModelEvaluator:
    """
    Evaluador de modelos entrenados
    """
    
    def __init__(self, modelo: Any, nombre: str = "Modelo"):
        self.modelo = modelo
        self.nombre = nombre
    
    def reporte_clasificacion(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> str:
        """
        Genera reporte de clasificacion
        """
        y_pred = self.modelo.predict(X_test)
        reporte = classification_report(y_test, y_pred)
        
        logger.info(f"\nReporte de clasificacion ({self.nombre}):\n{reporte}")
        return reporte
    
    def matriz_confusion(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        guardar: bool = True
    ) -> None:
        """
        Genera y guarda matriz de confusion
        """
        y_pred = self.modelo.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Sin Enfermedad', 'Con Enfermedad'],
            yticklabels=['Sin Enfermedad', 'Con Enfermedad']
        )
        plt.title(f'Matriz de Confusion - {self.nombre}')
        plt.ylabel('Valor Real')
        plt.xlabel('Prediccion')
        plt.tight_layout()
        
        if guardar:
            ruta = FIGURES_DIR / f'matriz_confusion_{self.nombre.lower()}.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Matriz guardada en: {ruta}")
        
        plt.close()
    
    def importancia_caracteristicas(
        self,
        feature_names: list,
        guardar: bool = True
    ) -> None:
        """
        Grafica importancia de caracteristicas (si el modelo lo soporta)
        """
        if not hasattr(self.modelo, 'feature_importances_'):
            logger.warning(f"{self.nombre} no soporta importancia de caracteristicas")
            return
        
        importancia = pd.DataFrame({
            'feature': feature_names,
            'importance': self.modelo.feature_importances_
        }).sort_values('importance', ascending=True)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=importancia, x='importance', y='feature', palette='viridis')
        plt.title(f'Importancia de Caracteristicas - {self.nombre}')
        plt.xlabel('Importancia')
        plt.tight_layout()
        
        if guardar:
            ruta = FIGURES_DIR / f'importancia_{self.nombre.lower()}.png'
            plt.savefig(ruta, dpi=300, bbox_inches='tight')
            logger.success(f"Importancia guardada en: {ruta}")
        
        plt.close()
    
    def evaluacion_completa(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> None:
        """
        Ejecuta evaluacion completa
        """
        self.reporte_clasificacion(X_test, y_test)
        self.matriz_confusion(X_test, y_test)
        self.importancia_caracteristicas(list(X_test.columns))
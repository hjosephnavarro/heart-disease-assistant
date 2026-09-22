from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from typing import Dict, Any, Tuple
import pandas as pd
from src.utils.logger import logger
from config.settings import MODEL_CONFIG


class ModelTrainer:
    """
    Entrenador de modelos de clasificacion
    """
    
    def __init__(self):
        self.modelos = self._crear_modelos()
        self.mejor_modelo = None
        self.mejor_nombre = None
        self.resultados = {}
    
    def _crear_modelos(self) -> Dict[str, Any]:
        """
        Define los modelos a entrenar
        """
        return {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                random_state=MODEL_CONFIG['random_state']
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=MODEL_CONFIG['random_state']
            ),
            'LogisticRegression': LogisticRegression(
                max_iter=1000,
                random_state=MODEL_CONFIG['random_state']
            )
        }
    
    def dividir_datos(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Divide los datos en entrenamiento y prueba
        """
        return train_test_split(
            X, y,
            test_size=MODEL_CONFIG['test_size'],
            random_state=MODEL_CONFIG['random_state'],
            stratify=y
        )
    
    def entrenar_todos(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, Dict]:
        """
        Entrena todos los modelos y retorna resultados
        """
        logger.info("Iniciando entrenamiento de modelos...")
        
        for nombre, modelo in self.modelos.items():
            logger.info(f"Entrenando {nombre}...")
            
            try:
                # Validacion cruzada
                cv_folds = min(MODEL_CONFIG['cv_folds'], len(X_train))
                cv_scores = cross_val_score(modelo, X_train, y_train, cv=cv_folds)
                
                # Entrenar
                modelo.fit(X_train, y_train)
                
                # Evaluar
                y_pred = modelo.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                
                self.resultados[nombre] = {
                    'modelo': modelo,
                    'accuracy': accuracy,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'y_pred': y_pred
                }
                
                logger.success(
                    f"{nombre}: Accuracy={accuracy:.3f}, "
                    f"CV={cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})"
                )
                
            except Exception as e:
                logger.error(f"Error entrenando {nombre}: {e}")
        
        # Seleccionar mejor modelo
        if self.resultados:
            self.mejor_nombre = max(
                self.resultados,
                key=lambda x: self.resultados[x]['accuracy']
            )
            self.mejor_modelo = self.resultados[self.mejor_nombre]['modelo']
            logger.success(
                f"Mejor modelo: {self.mejor_nombre} "
                f"(accuracy: {self.resultados[self.mejor_nombre]['accuracy']:.3f})"
            )
        
        return self.resultados
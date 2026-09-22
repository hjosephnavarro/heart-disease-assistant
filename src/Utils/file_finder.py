import os
import glob
from pathlib import Path
from typing import Optional, List
from src.utils.logger import logger


class FileFinder:
    """
    Clase para localizar archivos de datos en el sistema
    """
    
    def __init__(self, nombre_archivo: str):
        self.nombre_archivo = nombre_archivo
        self.ubicaciones_comunes = self._get_ubicaciones_comunes()
    
    def _get_ubicaciones_comunes(self) -> List[Path]:
        """
        Retorna ubicaciones comunes donde buscar el archivo
        """
        home = Path.home()
        return [
            Path.cwd() / self.nombre_archivo,
            home / "Downloads" / self.nombre_archivo,
            home / "Downloads" / "heart+disease" / self.nombre_archivo,
            home / "Downloads" / "heart_disease" / self.nombre_archivo,
            home / "Desktop" / self.nombre_archivo,
            home / "Desktop" / "heart+disease" / self.nombre_archivo,
            home / "Documents" / self.nombre_archivo,
        ]
    
    def buscar(self) -> Optional[Path]:
        """
        Busca el archivo en ubicaciones comunes y en el sistema
        """
        logger.info(f"Buscando archivo: {self.nombre_archivo}")
        
        # 1. Buscar en ubicaciones comunes
        for ubicacion in self.ubicaciones_comunes:
            if ubicacion.exists():
                logger.success(f"Archivo encontrado en: {ubicacion}")
                return ubicacion
        
        # 2. Buscar recursivamente en el directorio actual
        logger.info("Buscando recursivamente en el directorio actual...")
        archivos = list(Path.cwd().rglob(self.nombre_archivo))
        if archivos:
            logger.success(f"Archivo encontrado en: {archivos[0]}")
            return archivos[0]
        
        # 3. Buscar en el home del usuario
        logger.info("Buscando en el directorio home del usuario...")
        archivos = list(Path.home().rglob(self.nombre_archivo))
        if archivos:
            logger.success(f"Archivo encontrado en: {archivos[0]}")
            return archivos[0]
        
        # 4. Preguntar al usuario
        logger.warning(f"Archivo '{self.nombre_archivo}' no encontrado")
        ruta_usuario = input(
            f"\nIngresa la ruta completa del archivo '{self.nombre_archivo}' "
            "(o presiona Enter para cancelar): "
        ).strip().strip('"').strip("'")
        
        if ruta_usuario and Path(ruta_usuario).exists():
            return Path(ruta_usuario)
        
        logger.error("No se pudo localizar el archivo")
        return None
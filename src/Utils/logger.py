from loguru import logger
import sys
from config.settings import LOG_LEVEL, LOG_FILE

# Crear directorio de logs
LOG_FILE.parent.mkdir(exist_ok=True)

# Remover handler por defecto
logger.remove()

# Agregar handler para consola
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level=LOG_LEVEL,
    colorize=True
)

# Agregar handler para archivo
logger.add(
    LOG_FILE,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function} - {message}",
    level=LOG_LEVEL,
    rotation="10 MB",
    retention="1 week"
)

__all__ = ["logger"]
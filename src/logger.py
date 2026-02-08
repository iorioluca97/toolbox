"""
Sistema di logging robusto per il progetto toolbox.
Fornisce configurazione centralizzata, rotazione dei log, e formattazione personalizzata.
"""
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class ColoredFormatter(logging.Formatter):
    """Formatter con colori ANSI per output console."""

    # Codici colore ANSI
    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",   # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
        "RESET": "\033[0m",   # Reset
    }

    def format(self, record: logging.LogRecord) -> str:
        """Formatta il record con colori se output è una TTY."""
        log_color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        reset_color = self.COLORS["RESET"]

        # Applica colore solo se stdout è una TTY
        if sys.stdout.isatty():
            record.levelname = f"{log_color}{record.levelname}{reset_color}"
            record.name = f"\033[90m{record.name}{reset_color}"  # Grigio per nome logger

        return super().format(record)


class Logger:
    """
    Classe di logging robusta con configurazione centralizzata.

    Features:
    - Log su console e file
    - Rotazione automatica dei log file
    - Formattazione personalizzata con colori (console)
    - Livelli configurabili
    - Timestamp e caller info
    """

    _instance: Optional["Logger"] = None
    _initialized: bool = False

    def __new__(cls):
        """Singleton pattern per avere un'unica istanza di logger."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Inizializza il logger se non è già stato inizializzato."""
        if self._initialized:
            return

        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)

        # Nome file log con timestamp
        log_filename = self.log_dir / f"toolbox_{datetime.now().strftime('%Y%m%d')}.log"

        # Configurazione base
        self.logger = logging.getLogger("toolbox")
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False  # Evita duplicazione con root logger

        # Formatter dettagliato per file
        file_formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(funcName)s() | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # Formatter più compatto per console
        console_formatter = ColoredFormatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S"
        )

        # Handler per file con rotazione
        file_handler = logging.handlers.RotatingFileHandler(
            filename=log_filename,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,  # Mantieni 5 file di backup
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(file_formatter)

        # Handler per console
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)  # Console mostra solo INFO e superiori
        console_handler.setFormatter(console_formatter)

        # Aggiungi handler solo se non già presenti (evita duplicati)
        if not self.logger.handlers:
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

        self._initialized = True

    def set_level(self, level: str):
        """
        Imposta il livello di log globale.

        Args:
            level: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        """
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        self.logger.setLevel(numeric_level)
        for handler in self.logger.handlers:
            handler.setLevel(numeric_level)

    def set_console_level(self, level: str):
        """
        Imposta il livello di log solo per la console.

        Args:
            level: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        """
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        for handler in self.logger.handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stdout:
                handler.setLevel(numeric_level)

    def debug(self, message: str, *args, **kwargs):
        """Log a DEBUG level message."""
        self.logger.debug(message, *args, **kwargs)

    def info(self, message: str, *args, **kwargs):
        """Log an INFO level message."""
        self.logger.info(message, *args, **kwargs)

    def warning(self, message: str, *args, **kwargs):
        """Log a WARNING level message."""
        self.logger.warning(message, *args, **kwargs)

    def error(self, message: str, *args, **kwargs):
        """Log an ERROR level message."""
        self.logger.error(message, *args, **kwargs)

    def critical(self, message: str, *args, **kwargs):
        """Log a CRITICAL level message."""
        self.logger.critical(message, *args, **kwargs)

    def exception(self, message: str, *args, exc_info=True, **kwargs):
        """Log an exception with traceback."""
        self.logger.error(message, *args, exc_info=exc_info, **kwargs)

    def get_logger(self, name: Optional[str] = None):
        """
        Restituisce un logger child con nome specifico.

        Args:
            name: Nome del logger child (es. "pipeline", "detector")

        Returns:
            Logger child configurato
        """
        if name:
            return self.logger.getChild(name)
        return self.logger


# Istanza singleton globale
_logger_instance = Logger()
logger = _logger_instance.get_logger()

# Metodi di convenienza per compatibilità
def get_logger(name: Optional[str] = None):
    """Restituisce un logger configurato."""
    return _logger_instance.get_logger(name)

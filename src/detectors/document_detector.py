"""
Rileva il tipo di documento a partire da path o bytes.
Per ora supporta solo PDF; estendibile ad altri tipi.
"""
from pathlib import Path
from typing import Union
from src.logger import get_logger

logger = get_logger("detector")

# Magic bytes per tipo documento (primi byte del file)
PDF_MAGIC = b"%PDF"

SUPPORTED_TYPES = {"pdf"}


def detect(source: Union[str, Path, bytes]) -> str:
    """
    Inferisce il tipo di documento da path o contenuto raw.

    - Se source è str/Path: usa l'estensione del file.
    - Se source è bytes: usa i magic bytes (es. %PDF per PDF).

    Returns:
        Tipo documento, es. "pdf".
    Raises:
        ValueError: se il tipo non è supportato o non riconosciuto.
    """
    logger.debug(f"Rilevamento tipo documento per source: {type(source).__name__}")
    
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        logger.debug(f"Rilevamento da estensione: {suffix}")
        if suffix == ".pdf":
            logger.info(f"Tipo documento rilevato: PDF (da estensione {suffix})")
            return "pdf"
        logger.error(f"Estensione non supportata: {suffix}")
        raise ValueError(f"Tipo documento non supportato: estensione '{suffix}' (supportati: {SUPPORTED_TYPES})")

    if isinstance(source, bytes):
        logger.debug(f"Rilevamento da magic bytes (primi 4 byte: {source[:4]})")
        if source[:4] == PDF_MAGIC:
            logger.info("Tipo documento rilevato: PDF (da magic bytes)")
            return "pdf"
        logger.error(f"Magic bytes non riconosciuti: {source[:4]}")
        raise ValueError(
            f"Tipo documento non riconosciuto dai magic bytes (supportati: {SUPPORTED_TYPES})"
        )

    logger.error(f"Tipo source non valido: {type(source)}")
    raise TypeError(f"source deve essere str, Path o bytes, ottenuto: {type(source)}")

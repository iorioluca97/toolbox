from dataclasses import dataclass
import pdfplumber
from src.logger import get_logger

logger = get_logger("loader.pdf")

@dataclass
class LoadedDocument:
    type: str
    handler: pdfplumber.PDF
    pages: int
    metadata: dict
    source: any
    page_contents: dict
    extractions: dict

class PDFLoader:
    def load(self, source) -> LoadedDocument:
        logger.info(f"Caricamento PDF da: {source}")
        try:
            pdf = pdfplumber.open(source)
            pages_count = len(pdf.pages)
            logger.debug(f"PDF aperto: {pages_count} pagine trovate")
            
            document = LoadedDocument(
                type="pdf",
                handler=pdf,
                pages=pages_count,
                metadata={"producer": pdf.metadata},
                source=source,
                page_contents = {},
                extractions = {}

            )
            logger.info(f"PDF caricato con successo: {pages_count} pagine")
            return document
        except Exception as e:
            logger.exception(f"Errore durante il caricamento del PDF da {source}")
            raise
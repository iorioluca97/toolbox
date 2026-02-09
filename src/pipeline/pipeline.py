from src.loaders.pdf_loader import PDFLoader
from src.extractors.text_extractor import TextExtractor
from src.extractors.table_extractor import TablesExtractor
from src.extractors.image_extractor import ImageExtractor
from src.extractors.toc_extractor import TocExtractor
from src.logger import get_logger

logger = get_logger("pipeline")

# tipo documento -> (loader_class, [extractor_classes])
PIPELINE_REGISTRY = {
    "pdf": (PDFLoader, [TextExtractor, TocExtractor, TablesExtractor, ImageExtractor]),
}


class Pipeline:
    def __init__(self, loader, extractors):
        self.loader = loader
        self.extractors = extractors
        logger.debug(f"Pipeline inizializzata con loader={loader.__class__.__name__}, extractors={[e.__name__ for e in extractors]}")

    def run(self, source):
        # 1. load
        logger.info("Fase 1: Caricamento documento")
        document = self.loader.load(source)
        logger.info(f"Documento caricato: tipo={document.type}, pagine={document.pages}")

        # 2. extract
        logger.debug("Fase 2: Estrazione dati")
        results = {}
        for extractor_cls in self.extractors:
            logger.debug(f"Esecuzione extractor: {extractor_cls.__name__}")
            extractor = extractor_cls(document, results)
            results[extractor.name] = extractor.extract()
            logger.debug(f"Extractor {extractor.name} completato")

        logger.info(f"Pipeline completata. Risultati: {list(results.keys())}")
        return results

    @staticmethod
    def get_pipeline_for(document_type: str) -> "Pipeline":
        """
        Restituisce una Pipeline configurata per il tipo di documento.

        Args:
            document_type: es. "pdf"

        Returns:
            Pipeline con loader e extractors appropriati.

        Raises:
            KeyError: se il tipo non è registrato.
        """
        logger.debug(f"Richiesta pipeline per tipo documento: {document_type}")
        if document_type not in PIPELINE_REGISTRY:
            logger.error(f"Tipo documento '{document_type}' non registrato. Disponibili: {list(PIPELINE_REGISTRY.keys())}")
            raise KeyError(
                f"Tipo documento '{document_type}' non registrato. "
                f"Disponibili: {list(PIPELINE_REGISTRY.keys())}"
            )
        loader_cls, extractor_classes = PIPELINE_REGISTRY[document_type]
        logger.info(f"Pipeline configurata per tipo '{document_type}': loader={loader_cls.__name__}, extractors={[e.__name__ for e in extractor_classes]}")
        return Pipeline(loader=loader_cls(), extractors=extractor_classes)

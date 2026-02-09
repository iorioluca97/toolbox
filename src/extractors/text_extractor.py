from dataclasses import dataclass
from typing import Dict, List
from src.loaders.pdf_loader import LoadedDocument
from src.logger import get_logger

logger = get_logger("extractor.text")

@dataclass
class TextExtractor:    
    source: LoadedDocument
    name: str = "text_extractor"
    default_extra_attrs = [
        "fontname", 
        "size", 
        "stroking_color", 
        "non_stroking_color"]

    def extract(self) -> Dict[str, str]:
        logger.info(f"Estrazione testo da documento: {self.source.type}, {self.source.pages} pagine")
        self.content = self.source.handler
        extractions =  {
            "full_text": "",
            "extractions": []
        }
        
        try:
            page_contents = {}
            for i, page in enumerate(self.content.pages):
                logger.debug(f"Elaborazione pagina {i + 1}/{self.source.pages}")
                full_text = ""
                words = page.extract_words(
                    use_text_flow=True,
                    keep_blank_chars=False,
                    extra_attrs=self.default_extra_attrs
                )
                logger.debug(f"Pagina {i + 1}: {len(words)} parole estratte")
                
                for word in words:
                    full_text += word["text"] + " "
                page_contents[i] = full_text
                
                extractions["extractions"].append(words)

            extractions["page_contents"] = page_contents
            extractions["pages_count"] = self.source.pages
            extractions["metadata"] = self.source.metadata
            
            total_words = sum(len(page_words) for page_words in extractions["extractions"])

            total_words_log = 'parole totali' if total_words > 1 else 'parola totale'
            pages_log = 'pagine' if self.source.pages > 1 else 'pagina'
            logger.info(f"Estrazione completata: {total_words} {total_words_log} da {self.source.pages} {pages_log}")
            return LoadedDocument(
                type=self.source.type,
                handler=self.source.handler,
                pages=extractions["pages_count"],
                metadata=self.source.metadata,
                source=self.source.source,
                page_contents = extractions["page_contents"],
                extractions = extractions["extractions"]
            )
        except Exception as e:
            logger.exception("Errore durante l'estrazione del testo")
            raise







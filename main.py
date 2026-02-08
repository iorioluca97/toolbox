from src.detectors import detect
from src.pipeline import Pipeline
from src.logger import logger


def main():
    logger.info("=" * 60)
    logger.info("Avvio Toolbox - Elaborazione Documenti")
    logger.info("=" * 60)
    
    source = "test.pdf"
    logger.info(f"Source: {source}")
    
    try:
        doc_type = detect(source)
        logger.info(f"Tipo documento rilevato: {doc_type}")
        
        pipeline = Pipeline.get_pipeline_for(doc_type)
        results = pipeline.run(source=source)
        
        logger.info("Elaborazione completata con successo")
        logger.debug(f"Risultati: {list(results.keys())}")
        #print(results)
        
    except Exception as e:
        logger.exception(f"Errore durante l'elaborazione: {e}")
        raise
    finally:
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
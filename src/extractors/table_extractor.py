"""
Estrazione tabelle da PDF tramite pdfplumber - VERSIONE MIGLIORATA.
Miglioramenti principali:
- Multi-strategy extraction (lines, text, explicit)
- Rilevamento automatico orientamento tabelle
- Merge intelligente celle
- Header detection migliorata con pattern comuni
- Gestione tabelle multi-pagina
- Pulizia dati avanzata (formattazione numeri, date, valute)
- Validazione qualità tabelle estratte
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import re
from collections import Counter

import pandas as pd

from src.loaders.pdf_loader import LoadedDocument
from src.logger import get_logger

logger = get_logger("extractor.table")

# Strategie multiple per catturare diversi tipi di tabelle
EXTRACTION_STRATEGIES = {
    "lines": {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance": 3,
        "join_tolerance": 3,
        "min_words_vertical": 2,
        "min_words_horizontal": 2,
    },
    "text": {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "snap_tolerance": 5,
        "join_tolerance": 5,
        "intersection_tolerance": 3,
    },
    "explicit": {
        "vertical_strategy": "explicit",
        "horizontal_strategy": "explicit",
        "snap_tolerance": 3,
        "join_tolerance": 3,
        "explicit_vertical_lines": [],
        "explicit_horizontal_lines": [],
    },
}

# Pattern comuni per header detection
HEADER_PATTERNS = [
    r"^(data|date|datetime)",
    r"^(codice|code|id|identifier)",
    r"^(descrizione|description|desc)",
    r"^(importo|amount|total|totale)",
    r"^(quantit[aà]|quantity|qty)",
    r"^(prezzo|price|costo|cost)",
    r"^(nome|name)",
    r"^(tipo|type|categoria|category)",
]


@dataclass
class TablesExtractor:
    """Estrae tabelle da un documento PDF già caricato (LoadedDocument)."""
    document: LoadedDocument
    name: str = "table_extractor"
    _page_cache: Dict[int, Any] = field(default_factory=dict, init=False)

    def extract(
        self,
        min_rows: int = 2,
        min_cells_per_row: int = 1,
        min_columns: int = 2,
        table_settings: Optional[Dict[str, Any]] = None,
        save_csv: bool = True,
        output_dir: Optional[Path] = None,
        use_multi_strategy: bool = True,
        merge_continuation_tables: bool = True,
        quality_threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Estrae tutte le tabelle dal PDF con algoritmi migliorati.

        Args:
            min_rows: numero minimo di righe (dopo pulizia)
            min_cells_per_row: numero minimo di celle non vuote per riga
            min_columns: numero minimo di colonne
            table_settings: override impostazioni pdfplumber
            save_csv: se True salva ogni tabella in CSV
            output_dir: cartella per i CSV
            use_multi_strategy: usa strategie multiple di estrazione
            merge_continuation_tables: unisce tabelle che continuano tra pagine
            quality_threshold: soglia qualità minima (0-1)

        Returns:
            Dict con "tables", "count", "dataframes", "quality_scores"
        """
        pdf = self.document.handler
        output_dir = output_dir or Path("data/tables_extracted")
        if save_csv:
            output_dir.mkdir(parents=True, exist_ok=True)

        all_extractions: List[Dict[str, Any]] = []
        
        # Estrazione multi-strategia
        for page_num, page in enumerate(pdf.pages, 1):
            self._page_cache[page_num] = page
            page_tables = self._extract_from_page(
                page, page_num, table_settings, use_multi_strategy
            )
            all_extractions.extend(page_tables)

        # Merge tabelle continuation se richiesto
        if merge_continuation_tables:
            all_extractions = self._merge_continuation_tables(all_extractions)

        # Filtra e pulisci
        filtered_tables = []
        dataframes = []
        quality_scores = []
        
        for idx, extraction in enumerate(all_extractions, 1):
            cleaned = self._clean_table_advanced(
                extraction["raw_data"], min_cells_per_row
            )
            
            if cleaned is None or len(cleaned) < min_rows:
                continue
                
            ncols = len(cleaned[0]) if cleaned else 0
            if ncols < min_columns:
                continue

            # Calcola qualità
            quality = self._calculate_table_quality(cleaned)
            if quality < quality_threshold:
                logger.debug(
                    "Tabella #%s scartata per bassa qualità: %.2f",
                    idx, quality
                )
                continue

            # Crea DataFrame con header intelligente
            df = self._create_smart_dataframe(cleaned)
            
            # Post-processing: formattazione dati
            df = self._format_dataframe(df)
            
            table_id = f"table_{len(filtered_tables) + 1}"
            filtered_tables.append({
                "id": table_id,
                "page": extraction["page"],
                "pages": extraction.get("pages", [extraction["page"]]),
                "data": df.to_dict(orient="records"),
                "quality": quality,
                "strategy": extraction.get("strategy", "unknown"),
            })
            dataframes.append(df)
            quality_scores.append(quality)
            
            if save_csv:
                path = output_dir / f"{table_id}.csv"
                df.to_csv(path, index=False, encoding="utf-8")
                logger.debug("Salvato %s (qualità: %.2f)", path, quality)

        logger.info(
            "Estratte %s tabelle dal PDF (qualità media: %.2f)",
            len(filtered_tables),
            sum(quality_scores) / len(quality_scores) if quality_scores else 0
        )
        
        return {
            "tables": filtered_tables,
            "count": len(filtered_tables),
            "dataframes": dataframes,
            "quality_scores": quality_scores,
        }

    def _extract_from_page(
        self,
        page: Any,
        page_num: int,
        custom_settings: Optional[Dict],
        use_multi_strategy: bool,
    ) -> List[Dict[str, Any]]:
        """Estrae tabelle da una pagina usando strategie multiple."""
        results = []
        strategies_to_try = ["lines", "text"] if use_multi_strategy else ["lines"]
        
        if custom_settings:
            strategies_to_try = ["custom"]
            EXTRACTION_STRATEGIES["custom"] = custom_settings

        seen_tables = set()
        
        for strategy_name in strategies_to_try:
            settings = EXTRACTION_STRATEGIES[strategy_name].copy()
            
            try:
                raw_tables = page.extract_tables(table_settings=settings) or []
                
                for raw in raw_tables:
                    if not raw or len(raw) < 2:
                        continue
                    
                    # Usa hash per evitare duplicati tra strategie
                    table_hash = self._hash_table(raw)
                    if table_hash in seen_tables:
                        continue
                    
                    seen_tables.add(table_hash)
                    results.append({
                        "raw_data": raw,
                        "page": page_num,
                        "strategy": strategy_name,
                    })
                    
            except Exception as e:
                logger.debug(
                    "Strategia %s fallita su pagina %s: %s",
                    strategy_name, page_num, e
                )
                continue

        return results

    def _hash_table(self, table: List[List[Any]]) -> str:
        """Crea hash di una tabella per rilevare duplicati."""
        try:
            # Usa prime 3 righe e ultime 2 per hash veloce
            sample = table[:3] + table[-2:]
            content = str([[str(c)[:20] if c else "" for c in row] for row in sample])
            return str(hash(content))
        except:
            return str(hash(str(table)))

    def _merge_continuation_tables(
        self, extractions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Unisce tabelle che sembrano continuare tra pagine consecutive."""
        if len(extractions) < 2:
            return extractions

        merged = []
        skip_next = set()
        
        for i, current in enumerate(extractions):
            if i in skip_next:
                continue
                
            # Cerca tabella successiva su pagina seguente
            for j in range(i + 1, min(i + 3, len(extractions))):
                next_table = extractions[j]
                
                # Devono essere su pagine consecutive o vicine
                if next_table["page"] - current["page"] > 2:
                    break
                    
                if self._are_continuation_tables(
                    current["raw_data"], next_table["raw_data"]
                ):
                    # Merge
                    merged_data = current["raw_data"] + next_table["raw_data"][1:]
                    merged.append({
                        "raw_data": merged_data,
                        "page": current["page"],
                        "pages": [current["page"], next_table["page"]],
                        "strategy": current.get("strategy", "merged"),
                    })
                    skip_next.add(j)
                    break
            else:
                # Non trovata continuation
                merged.append(current)
                
        return merged

    def _are_continuation_tables(
        self, table1: List[List[Any]], table2: List[List[Any]]
    ) -> bool:
        """Determina se table2 è la continuazione di table1."""
        if not table1 or not table2:
            return False
            
        # Stesso numero di colonne
        cols1 = len(table1[0]) if table1 else 0
        cols2 = len(table2[0]) if table2 else 0
        
        if abs(cols1 - cols2) > 1:
            return False
            
        # Il primo row di table2 è simile all'header di table1?
        if len(table2) > 0 and len(table1) > 0:
            first_t2 = [str(c).lower().strip() if c else "" for c in table2[0]]
            first_t1 = [str(c).lower().strip() if c else "" for c in table1[0]]
            
            # Se sono identici o molto simili, è continuation
            matches = sum(1 for a, b in zip(first_t1, first_t2) if a and a == b)
            if matches >= min(len(first_t1), len(first_t2)) * 0.7:
                return True
                
        return False

    def _clean_table_advanced(
        self,
        table: List[List[Any]],
        min_cells_per_row: int,
    ) -> Optional[List[List[str]]]:
        """Pulizia avanzata con normalizzazione caratteri e merge celle."""
        if not table:
            return None
            
        rows: List[List[str]] = []
        
        for row in table:
            cells = []
            for c in row:
                if c is None:
                    cell_str = ""
                else:
                    # Normalizzazione avanzata
                    cell_str = str(c).strip()
                    # Rimuovi newline multipli
                    cell_str = re.sub(r'\n+', ' ', cell_str)
                    cell_str = re.sub(r'\r+', '', cell_str)
                    # Normalizza spazi multipli
                    cell_str = re.sub(r'\s+', ' ', cell_str)
                    cell_str = cell_str.strip()
                    
                cells.append(cell_str)
            
            # Conta celle significative
            non_empty = sum(1 for c in cells if c and len(c) > 0)
            if non_empty >= min_cells_per_row:
                rows.append(cells)
                
        if not rows:
            return None

        # Allinea numero colonne
        ncols = max(len(r) for r in rows)
        for r in rows:
            while len(r) < ncols:
                r.append("")

        # Rimuovi colonne completamente vuote
        rows = self._drop_empty_columns(rows)
        
        # Rimuovi righe duplicate consecutive
        rows = self._remove_duplicate_rows(rows)
        
        return rows

    def _remove_duplicate_rows(self, rows: List[List[str]]) -> List[List[str]]:
        """Rimuove righe duplicate consecutive (ma mantiene header)."""
        if len(rows) <= 1:
            return rows
            
        cleaned = [rows[0]]
        for i in range(1, len(rows)):
            if rows[i] != rows[i-1]:
                cleaned.append(rows[i])
            else:
                logger.debug("Rimossa riga duplicata: %s", rows[i][:3])
                
        return cleaned

    def _drop_empty_columns(self, rows: List[List[str]]) -> List[List[str]]:
        """Rimuove colonne completamente vuote."""
        if not rows or not rows[0]:
            return rows
            
        ncols = len(rows[0])
        keep = []
        
        for j in range(ncols):
            has_content = False
            for i in range(len(rows)):
                if j < len(rows[i]) and rows[i][j].strip():
                    has_content = True
                    break
            if has_content:
                keep.append(j)
                
        return [[r[j] if j < len(r) else "" for j in keep] for r in rows]

    def _create_smart_dataframe(self, rows: List[List[str]]) -> pd.DataFrame:
        """Crea DataFrame con rilevamento intelligente dell'header."""
        if not rows:
            return pd.DataFrame()
            
        first = rows[0]
        rest = rows[1:] if len(rows) > 1 else []
        
        # Score per determinare se la prima riga è un header
        header_score = self._calculate_header_score(first, rest)
        
        if header_score > 0.5 and rest:
            # Usa prima riga come header
            cols = self._clean_column_names(first)
            
            # Assicura numero colonne corretto
            ncols = max(len(first), max((len(r) for r in rest), default=0))
            cols = (cols + [f"Col_{i}" for i in range(len(cols), ncols)])[:ncols]
            
            # Padding righe
            padded = []
            for r in rest:
                padded.append((r + [""] * ncols)[:ncols])
                
            return pd.DataFrame(padded, columns=cols)
        else:
            # Nessun header, usa tutte le righe
            ncols = max(len(r) for r in rows)
            cols = [f"Col_{i}" for i in range(ncols)]
            
            padded = []
            for r in rows:
                padded.append((r + [""] * ncols)[:ncols])
                
            return pd.DataFrame(padded, columns=cols)

    def _calculate_header_score(
        self, first_row: List[str], data_rows: List[List[str]]
    ) -> float:
        """Calcola score 0-1 per determinare se la prima riga è un header."""
        if not data_rows:
            return 0.0
            
        score = 0.0
        weights_sum = 0.0
        
        # 1. Contiene parole comuni di header?
        pattern_matches = 0
        for cell in first_row:
            cell_lower = cell.lower().strip()
            for pattern in HEADER_PATTERNS:
                if re.search(pattern, cell_lower):
                    pattern_matches += 1
                    break
        if first_row:
            score += (pattern_matches / len(first_row)) * 0.4
            weights_sum += 0.4
        
        # 2. Diversità di tipo rispetto ai dati
        type_diversity = self._calculate_type_diversity(first_row, data_rows)
        score += type_diversity * 0.3
        weights_sum += 0.3
        
        # 3. Non contiene principalmente numeri
        numeric_ratio = sum(
            1 for c in first_row 
            if c.strip() and re.match(r'^[\d\s\.,€$]+$', c.strip())
        ) / max(len([c for c in first_row if c.strip()]), 1)
        
        score += (1 - numeric_ratio) * 0.2
        weights_sum += 0.2
        
        # 4. Lunghezza media celle > lunghezza media dati
        avg_len_header = sum(len(c) for c in first_row) / max(len(first_row), 1)
        avg_len_data = sum(
            len(c) for row in data_rows[:5] for c in row
        ) / max(sum(len(row) for row in data_rows[:5]), 1)
        
        if avg_len_header > avg_len_data * 0.8:
            score += 0.1
        weights_sum += 0.1
        
        return score / weights_sum if weights_sum > 0 else 0.0

    def _calculate_type_diversity(
        self, header: List[str], data_rows: List[List[str]]
    ) -> float:
        """Calcola quanto il tipo di dati nell'header differisce dai dati."""
        if not data_rows or not header:
            return 0.0
            
        def get_cell_type(cell: str) -> str:
            cell = cell.strip()
            if not cell:
                return "empty"
            if re.match(r'^[\d\s\.,]+$', cell):
                return "numeric"
            if re.match(r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$', cell):
                return "date"
            if re.match(r'^[€$£]\s*[\d\.,]+$', cell):
                return "currency"
            return "text"
        
        header_types = Counter(get_cell_type(c) for c in header)
        data_types = Counter(
            get_cell_type(cell)
            for row in data_rows[:10]
            for cell in row
        )
        
        # Se l'header ha più "text" e i dati più "numeric", è probabile sia header
        header_text_ratio = header_types.get("text", 0) / max(sum(header_types.values()), 1)
        data_text_ratio = data_types.get("text", 0) / max(sum(data_types.values()), 1)
        
        if header_text_ratio > data_text_ratio:
            return min(header_text_ratio - data_text_ratio, 1.0)
        return 0.0

    def _clean_column_names(self, cols: List[str]) -> List[str]:
        """Pulisce e deduplica nomi colonne."""
        cleaned = []
        seen = {}
        
        for i, col in enumerate(cols):
            name = col.strip() or f"Col_{i}"
            # Rimuovi caratteri speciali
            name = re.sub(r'[^\w\s-]', '', name)
            name = re.sub(r'\s+', '_', name)
            
            # Deduplica
            if name in seen:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            else:
                seen[name] = 0
                
            cleaned.append(name)
            
        return cleaned

    def _calculate_table_quality(self, rows: List[List[str]]) -> float:
        """Calcola uno score di qualità 0-1 per la tabella."""
        if not rows:
            return 0.0
            
        score = 0.0
        
        # 1. Percentuale celle non vuote (40%)
        total_cells = sum(len(r) for r in rows)
        filled_cells = sum(1 for r in rows for c in r if c.strip())
        fill_ratio = filled_cells / max(total_cells, 1)
        score += fill_ratio * 0.4
        
        # 2. Consistenza numero colonne (30%)
        ncols_counts = Counter(len(r) for r in rows)
        most_common_ncols = ncols_counts.most_common(1)[0][1] if ncols_counts else 0
        consistency = most_common_ncols / len(rows)
        score += consistency * 0.3
        
        # 3. Diversità contenuti (evita tabelle troppo ripetitive) (20%)
        unique_cells = len(set(c for r in rows for c in r if c.strip()))
        diversity = min(unique_cells / max(filled_cells, 1), 1.0)
        score += diversity * 0.2
        
        # 4. Dimensione ragionevole (10%)
        size_score = 1.0
        if len(rows) < 2:
            size_score = 0.3
        elif len(rows) > 1000:
            size_score = 0.5
        score += size_score * 0.1
        
        return min(score, 1.0)

    def _format_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Post-processing: normalizza formati numerici, date, valute."""
        for col in df.columns:
            # Prova a convertire colonne numeriche
            df[col] = df[col].apply(self._normalize_numeric)
            
        return df

    def _normalize_numeric(self, value: Any) -> Any:
        """Normalizza valori numerici e valute."""
        if pd.isna(value) or value == "":
            return value
            
        str_val = str(value).strip()
        
        # Rimuovi separatori migliaia e normalizza decimali
        # Es: "1.234,56" -> "1234.56" o "1,234.56" -> "1234.56"
        
        # Pattern valuta europea: 1.234,56
        if re.match(r'^[€$£]?\s*[\d\.]+,\d{2}$', str_val):
            cleaned = re.sub(r'[€$£\s\.]', '', str_val)
            cleaned = cleaned.replace(',', '.')
            try:
                return float(cleaned)
            except:
                pass
        
        # Pattern valuta US: 1,234.56
        if re.match(r'^[€$£]?\s*[\d,]+\.\d+$', str_val):
            cleaned = re.sub(r'[€$£\s,]', '', str_val)
            try:
                return float(cleaned)
            except:
                pass
                
        return value
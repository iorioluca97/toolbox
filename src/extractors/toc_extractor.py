from src.loaders.pdf_loader import LoadedDocument
from src.logger import get_logger
from dataclasses import dataclass
from pypdf import PdfReader
import fitz  # PyMuPDF



logger = get_logger("extractor.table")

@dataclass
class TocExtractor:
    document: LoadedDocument
    name: str = "toc_extractor"
    toc_pieces  = []


    def extract(
        self, 
        **kwargs
    ):
        # 1st method
        reader = PdfReader("test.pdf")
        outlines = reader.outline  # o reader.outlines a seconda versione
        reader_toc = self.extract_with_reader(outlines)

        if len(reader_toc) > 0:
            return reader_toc

        doc = fitz.open("test.pdf")

            
        toc_struct = [
            {"level": lvl, "title": title, "page": page}
            for lvl, title, page, *_ in doc.get_toc(simple=False)
        ]

        print(toc_struct)



    def parse_outline(self, outline, level=0):
        toc = []
        for i, item in enumerate(outline):
            if isinstance(item, list):
                self.parse_outline(item, level + 1)
            else:
                print("  " * level + item.title)
                
                if level == 0:
                    self.toc_pieces.append(str(i) + '_main_'  + str(level) + '$$$ ' + item.title) 
                else:
                    self.toc_pieces.append(str(i) + '_nested_' + str(level) + '$$$ ' + item.title) 


        
    def extract_with_reader(self, outlines):
        self.parse_outline(outlines)

        structured_toc = {}
        for piece in self.toc_pieces:
            positional_order = piece.split('_')[0]
            main_hierarchy_level = 'main' if piece.replace(positional_order, '').startswith('_main') else 'nested'
            sub_hierarchy_level = piece.replace(positional_order+'_'+main_hierarchy_level+'_', '').split('$$$')[0]
            title = piece.split('$$$')[-1]

            if main_hierarchy_level == 'main':
                structured_toc[title] = {
                    'is_chapter' : True,
                    'is_sub_chapter': False,
                    'positional_order': positional_order,
                    'sub_hierarchy_level': sub_hierarchy_level,
                    'sub_chapters': []
                    }
                last_main_title = title

            else: 
               structured_toc[last_main_title]['sub_chapters'].append({
                    'sub_title': title,
                    'is_chapter' : False,
                    'is_sub_chapter': True,
                    'positional_order': positional_order,
                    'sub_hierarchy_level': sub_hierarchy_level})


        
        return structured_toc

    
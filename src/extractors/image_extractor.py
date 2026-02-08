from dataclasses import dataclass
import fitz
from src.logger import get_logger
import base64
from typing import Dict, List, Optional
from PIL import Image
import io
import os
from src.loaders.pdf_loader import LoadedDocument

logger = get_logger("extractor.image")

@dataclass
class ImageExtractor:
    document: LoadedDocument
    name: str = "image_extractor"

    def __post_init__(self):
        self.fitz_content = fitz.open(self.document.source, filetype="pdf")


    def extract(self):
        """
        Given raw bytes, extracts images from the document.
        Args:
            raw_bytes (bytes): The raw bytes of the document.
        Returns:
            List[bytes]: A list of bytes representing the extracted images.
        """
        images = []
        try:
            for page_num, page in enumerate(self.fitz_content):
                page_images = self._process_page_images(self.fitz_content, page, page_num)
                images.extend(page_images)
                for img_dict in page_images:
                    img_path = self._save_image(img_dict)
                    img_dict["saved_path"] = img_path
        except Exception as e:
            logger.error(f"Error extracting images: {str(e)}")
            return []

        logger.debug(f"Extracted {len(images)} images from the document.")
        logger.debug(f"Image Keys: {images[0].keys() if images else 'No images found'}")
        return images

    def _process_page_images(self, doc, page, page_num: int) -> List[Dict]:
            '''
            Process all images in a single page.

            Args:
                doc: The PyMuPDF document object.
                page: The page object.
                page_num (int): The page number.

            Returns:
                List[Dict]: A list of dictionaries containing image metadata.
            '''
            page_images = []
            loaded_page = doc.load_page(page_num)
            page_dims = loaded_page.get_text("dict")
            page_area = round(float(page_dims["width"]) * float(page_dims["height"]))

            for img_idx, img_info in enumerate(
                page.get_image_info(hashes=True, xrefs=True)
            ):
                image_data = self._extract_single_image(
                    doc, img_info, page_num, img_idx, page_area, page
                )
                if image_data:
                    page_images.append(image_data)

            return page_images

    def _extract_single_image(
            self, doc, img_info, page_num: int, img_idx: int, page_area: float, page
        ) -> Optional[Dict]:
            """
            Extract and process a single image if it meets criteria.

            Args:
                doc: The PyMuPDF document object.
                img_info: The image information dictionary.
                page_num (int): The page number.
                img_idx (int): The image index.
                page_area (float): The area of the page.
                page: The page object.
            """
            try:
                xref = img_info["xref"]
                if xref == 0:
                    return None

                base_image = doc.extract_image(xref)
                if not base_image:
                    return None

                if self._is_all_black(base_image["image"]):
                    return None

                bbox = fitz.Rect(img_info["bbox"])
                image_area = round(bbox.width * bbox.height)

                # Skip images that don't meet size criteria
                if not self._is_valid_image(image_area, page_area, page, bbox):
                   return None

                return {
                    "raw_bytes": base_image["image"],
                    "base64_data": base64.b64encode(base_image["image"]).decode(),
                    "filename": f"page{page_num}_img{img_idx}.{base_image['ext']}",
                    "format": base_image["ext"],
                    "page_number": page_num,
                    "size": f"{base_image['width']}x{base_image['height']}"
            }


            except Exception as e:
                logger.error(
                    f"Error processing image {img_idx} on page {page_num}: {str(e)}"
                )
                return None
    
    def _is_all_black(self, img_bytes: bytes, threshold: float = 0.98) -> bool:
        """
        Check if an image is all black or mostly black.

        Args:
            img_bytes (bytes): The image content in bytes.
            threshold (float): The threshold for determining if the image is black.

        Returns:
            True if the image is (mostly) black.
        """
        with Image.open(io.BytesIO(img_bytes)) as img:
            img = img.convert("L")  # Convert to grayscale
            pixels = list(img.getdata())
            total_pixels = len(pixels)

            black_pixels = sum(1 for p in pixels if p < 10)  # Tolerance for near-black
            black_ratio = black_pixels / total_pixels

            return black_ratio >= threshold

    def _is_valid_image(
        self,
        image_area: int,
        page_area: int,
        page,
        bbox: dict,
        percentage_threshold: float = 0.05,
        header_pct: float = 0.1,
        footer_pct: float = 0.1,
        ) -> bool:
            """
            Check if image area is greater than the threshold percentage of the page area
            and is not in the header/footer zones.

            Args:
                image_area: Area of the image.
                page_area: Area of the page.
                page: The page object.
                bbox: Bounding box of the image.
                percentage_threshold: Percentage threshold for image size.
                header_pct: Percentage of the page height for header zone.
                footer_pct: Percentage of the page height for footer zone.

            Returns:
                True if the image is valid (size and position).
            """
            threshold = page_area * percentage_threshold
            is_bigger_enough = image_area >= threshold

            page_height = page.rect.height
            header_limit = header_pct * page_height
            footer_limit = (1 - footer_pct) * page_height

            # TRUE if the image is NOT in header or footer
            is_in_the_middle = bbox.y0 >= header_limit and bbox.y1 <= footer_limit

            return is_bigger_enough and is_in_the_middle


    def _save_image(self, image_dict: Dict, output_dir: str = "data/images_extracted") -> str:
        """
        Save a single image to the filesystem.

        Args:
            image_dict (Dict): The image dictionary returned by _extract_single_image.
            output_dir (str): Folder where to save the images.

        Returns:
            str: Full path of the saved image.
        """
        os.makedirs(output_dir, exist_ok=True)
        filename = image_dict["filename"]
        path = os.path.join(output_dir, filename)

        try:
            with open(path, "wb") as f:
                f.write(image_dict["raw_bytes"])
            return path
        except Exception as e:
            logger.error(f"Error saving image {filename}: {str(e)}")
            return ""
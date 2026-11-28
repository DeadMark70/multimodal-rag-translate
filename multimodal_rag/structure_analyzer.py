"""
Structure Analyzer for Multimodal RAG (Datalab API)

Extracts text and visual elements from PDF documents using Datalab Layout API.
Designed for RAG pipeline with API-based processing.

Datalab (USA) - Commercial API
"""

# Standard library
import logging
import os
import re
from typing import List, Dict, Any, Tuple, Optional
from uuid import uuid4

# Third-party
import cv2
import numpy as np
from pdf2image import convert_from_path

# Local application
from core.providers import DatalabProvider, ProviderError, get_datalab_provider
from .schemas import ExtractedDocument, TextChunk, VisualElement, VisualElementType

# Configure logging
logger = logging.getLogger(__name__)

class StructureAnalyzer:
    """
    Extracts PDF text and figures with local Marker in local-only mode, or with Datalab.
    
    Falls back to local image processing for visual element cropping.
    """

    # Label mapping for visual elements
    VISUAL_LABELS = {'picture', 'figure', 'table', 'formula', 'chart', 'image'}
    TEXT_LABELS = {'text', 'section-header', 'caption', 'list-item', 'footnote',
                   'page-header', 'page-footer', 'title', 'paragraph'}

    def __init__(self, datalab_provider: Optional[DatalabProvider] = None) -> None:
        """Initializes the StructureAnalyzer."""
        self._datalab_provider = datalab_provider or get_datalab_provider()

    def _extract_figure_context(
        self,
        markdown_text: str,
        image_filename: str,
        page_num: int
    ) -> Tuple[str, str]:
        """
        從 Markdown 提取圖片的上下文資訊。
        
        Args:
            markdown_text: 完整的 Markdown 文字
            image_filename: 圖片檔案名稱
            page_num: 頁碼
        
        Returns:
            (context_text, figure_reference): 周圍文字和圖片引用標識
        """
        context_text = ""
        figure_ref = ""
        
        if not markdown_text:
            return context_text, figure_ref
        
        # 嘗試在 Markdown 中找到圖片引用
        escaped_name = re.escape(image_filename)
        img_pattern = rf"!\[([^\]]*)\]\([^)]*{escaped_name}[^)]*\)"
        match = re.search(img_pattern, markdown_text)
        
        if match:
            # 提取圖片前後各 200 字作為上下文
            start_pos = max(0, match.start() - 200)
            end_pos = min(len(markdown_text), match.end() + 200)
            context_text = markdown_text[start_pos:end_pos].strip()
            
            # 提取圖片的 alt text
            alt_text = match.group(1)
            if alt_text:
                context_text = f"[Alt: {alt_text}] {context_text}"
        
        # 嘗試匹配圖片引用標識 (Figure 1, 圖一, Fig. 1)
        ref_patterns = [
            r"(?:Figure|Fig\.?)\s*(\d+)",      # Figure 1, Fig. 1
            r"圖\s*[一二三四五六七八九十\d]+",   # 圖一, 圖1
            r"表\s*[一二三四五六七八九十\d]+",   # 表一 (雖然是 table，可能在 caption 中)
        ]
        
        search_text = context_text if context_text else markdown_text
        for pattern in ref_patterns:
            ref_match = re.search(pattern, search_text, re.IGNORECASE)
            if ref_match:
                figure_ref = ref_match.group(0)
                break
        
        # 如果沒找到圖片引用，用頁碼作為備用
        if not figure_ref:
            figure_ref = f"Page {page_num} Image"
        
        return context_text[:500], figure_ref  # 限制上下文長度

    def _call_datalab_layout_api(self, pdf_path: str) -> Dict[str, Any]:
        """
        Calls Datalab API for layout detection and OCR.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            API response with layout information.
        """
        return self._datalab_provider.request_layout_analysis(pdf_path)

    def _extract_visual_elements_locally(
        self,
        pil_images: List,
        api_result: Dict[str, Any],
        visuals_dir: str,
        markdown_text: str = ""
    ) -> List[VisualElement]:
        """
        Extracts and crops visual elements from PDF images based on API layout info.

        Args:
            pil_images: List of PIL images from PDF.
            api_result: Datalab API response with layout info.
            visuals_dir: Directory to save cropped images.
            markdown_text: Full markdown text for context extraction.

        Returns:
            List of VisualElement objects with context information.
        """
        visual_elements: List[VisualElement] = []
        
        pages = api_result.get("pages", [])
        if not pages:
            # Fallback: try to find elements in root
            elements = api_result.get("elements", api_result.get("blocks", []))
            if elements:
                pages = [{"page_number": 1, "elements": elements}]
        
        for page_data in pages:
            page_num = page_data.get("page_number", page_data.get("page", 1))
            
            if page_num > len(pil_images):
                continue
                
            pil_image = pil_images[page_num - 1]
            img_array = np.array(pil_image)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            h, w = img_bgr.shape[:2]
            
            elements = page_data.get("elements", page_data.get("blocks", []))
            
            for element in elements:
                label = element.get("label", element.get("type", "")).lower()
                
                if label in self.VISUAL_LABELS:
                    bbox = element.get("bbox", element.get("polygon", element.get("box", [])))
                    
                    if not bbox or len(bbox) < 4:
                        continue
                    
                    # Handle different bbox formats
                    if isinstance(bbox[0], (list, tuple)):
                        # Polygon format: [[x1,y1], [x2,y2], ...]
                        x_coords = [p[0] for p in bbox]
                        y_coords = [p[1] for p in bbox]
                        x1, y1 = int(min(x_coords)), int(min(y_coords))
                        x2, y2 = int(max(x_coords)), int(max(y_coords))
                    else:
                        # [x1, y1, x2, y2] or [x1, y1, w, h] format
                        x1, y1 = int(bbox[0]), int(bbox[1])
                        if len(bbox) == 4:
                            x2, y2 = int(bbox[2]), int(bbox[3])
                            # Check if width/height format
                            if x2 < x1 or y2 < y1:
                                x2, y2 = x1 + x2, y1 + y2
                        else:
                            continue
                    
                    # Bounds checking
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    cropped = img_bgr[y1:y2, x1:x2]
                    
                    if cropped.size > 0:
                        vid = uuid4()
                        img_filename = f"img_{vid}.jpg"
                        img_path = os.path.join(visuals_dir, img_filename)
                        cv2.imwrite(img_path, cropped)
                        
                        elem_type = VisualElementType.FIGURE
                        if 'table' in label:
                            elem_type = VisualElementType.TABLE
                        elif 'formula' in label or 'equation' in label:
                            elem_type = VisualElementType.FORMULA
                        
                        # 提取圖片上下文（僅對 FIGURE 類型）
                        context_text = ""
                        figure_ref = ""
                        if elem_type == VisualElementType.FIGURE and markdown_text:
                            context_text, figure_ref = self._extract_figure_context(
                                markdown_text, img_filename, page_num
                            )
                        
                        visual_elements.append(VisualElement(
                            id=vid,
                            type=elem_type,
                            page_number=page_num,
                            image_path=img_path,
                            bbox=[x1, y1, x2, y2],
                            original_text=element.get("text", ""),
                            context_text=context_text if context_text else None,
                            figure_reference=figure_ref if figure_ref else None
                        ))
        
        return visual_elements

    def _extract_text_chunks(self, api_result: Dict[str, Any]) -> List[TextChunk]:
        """
        Extracts text chunks from API response.

        Args:
            api_result: Datalab API response.

        Returns:
            List of TextChunk objects.
        """
        text_chunks: List[TextChunk] = []
        
        pages = api_result.get("pages", [])
        
        if pages:
            for page_data in pages:
                page_num = page_data.get("page_number", page_data.get("page", 1))
                page_text = page_data.get("markdown", page_data.get("text", ""))
                
                if page_text:
                    text_chunks.append(TextChunk(
                        page_number=page_num,
                        content=page_text,
                        chunk_id=str(uuid4())
                    ))
        else:
            # Fallback: use full markdown
            full_text = api_result.get("markdown", api_result.get("text", ""))
            if full_text:
                text_chunks.append(TextChunk(
                    page_number=1,
                    content=full_text,
                    chunk_id=str(uuid4())
                ))
        
        return text_chunks

    def extract_from_pdf(
        self,
        pdf_path: str,
        user_id: str,
        doc_id: str,
        output_base_dir: str
    ) -> ExtractedDocument:
        """
        Extracts text chunks and visual elements from a PDF.

        Args:
            pdf_path: Path to the PDF file.
            user_id: User's ID for metadata.
            doc_id: Document's UUID.
            output_base_dir: Directory to save cropped visual elements.

        Returns:
            ExtractedDocument with text chunks and visual elements.

        Raises:
            ValueError: If PDF conversion fails.
        """
        from core.runtime_config import get_runtime_provider_config

        if get_runtime_provider_config().privacy_mode == "local_ai_only":
            from pdfserviceMD.local_marker_service import ocr_with_local_marker
            from pdfserviceMD.translation_chunker import split_by_page_markers
            from pdfserviceMD.image_processor import create_visual_elements, extract_images_from_markdown

            markdown = ocr_with_local_marker(pdf_path)
            return ExtractedDocument(
                doc_id=doc_id, user_id=user_id,
                text_chunks=[TextChunk(page_number=page, content=content, chunk_id=str(uuid4()))
                             for page, content in split_by_page_markers(markdown)],
                visual_elements=create_visual_elements(extract_images_from_markdown(markdown, output_base_dir)),
            )
        visuals_dir = os.path.normpath(os.path.join(output_base_dir, "visuals"))
        os.makedirs(visuals_dir, exist_ok=True)

        # Convert PDF to images for visual element cropping
        try:
            pil_images = convert_from_path(pdf_path)
        except Exception as e:
            logger.error(f"PDF conversion failed: {e}")
            raise ValueError(f"Failed to convert PDF: {str(e)}")

        logger.info(f"Processing PDF with {len(pil_images)} pages via Datalab API")

        # Call Datalab API
        try:
            api_result = self._call_datalab_layout_api(pdf_path)
        except ProviderError as e:
            logger.error(f"Datalab API failed: {e}")
            # Return empty result on API failure
            return ExtractedDocument(
                doc_id=doc_id,
                user_id=user_id,
                text_chunks=[],
                visual_elements=[]
            )
        except Exception as e:
            logger.error(f"Datalab API failed: {e}")
            # Return empty result on API failure
            return ExtractedDocument(
                doc_id=doc_id,
                user_id=user_id,
                text_chunks=[],
                visual_elements=[]
            )

        # Extract text chunks
        text_chunks = self._extract_text_chunks(api_result)
        
        # 組合完整 Markdown 文字用於上下文提取
        full_markdown = "\n\n".join(chunk.content for chunk in text_chunks)
        
        # Extract and crop visual elements (with context)
        visual_elements = self._extract_visual_elements_locally(
            pil_images, api_result, visuals_dir, markdown_text=full_markdown
        )

        logger.info(f"Extraction complete: {len(text_chunks)} chunks, {len(visual_elements)} visuals")

        return ExtractedDocument(
            doc_id=doc_id,
            user_id=user_id,
            text_chunks=text_chunks,
            visual_elements=visual_elements
        )


# Global instance (lazy loaded)
analyzer = StructureAnalyzer()

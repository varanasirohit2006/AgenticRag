import base64
import io
import json
import logging
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from app.rag.llm_factory import get_llm, invoke_multimodal

logger = logging.getLogger(__name__)

SUPPORTED = {".pdf"}


def _ensure_ocr_paths() -> None:
    """Add common Windows Tesseract and Poppler folders to PATH and configure pytesseract."""
    candidates = [
        r"C:\Program Files\Tesseract-OCR",
        r"C:\Program Files (x86)\Tesseract-OCR",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for p in winget_pkgs.glob("*Poppler*/**/Library/bin"):
                candidates.append(str(p))

    current_path = os.environ.get("PATH", "")
    for folder in candidates:
        if Path(folder).exists() and folder not in current_path:
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"

    for folder in (r"C:\Program Files\Tesseract-OCR", r"C:\Program Files (x86)\Tesseract-OCR"):
        exe = Path(folder) / "tesseract.exe"
        if exe.exists():
            try:
                import pytesseract

                pytesseract.pytesseract.tesseract_cmd = str(exe)
            except Exception:
                pass
            break


def extract_ocr_from_images(images: List[str]) -> str:
    """Run Tesseract OCR on extracted base64 images (used in both API and Local modes)."""
    if not images:
        return ""

    _ensure_ocr_paths()
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    ocr_parts: List[str] = []
    for idx, image_b64 in enumerate(images, 1):
        try:
            raw_bytes = base64.b64decode(image_b64)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                text = pytesseract.image_to_string(img).strip()
            if text:
                ocr_parts.append(f"[Image {idx} OCR]\n{text}")
        except Exception as exc:
            logger.warning("Tesseract OCR failed on image %s: %s", idx, exc)

    return "\n\n".join(ocr_parts)


def partition_document(file_path: str):
    """Extract elements from PDF using unstructured."""
    from unstructured.partition.pdf import partition_pdf

    _ensure_ocr_paths()
    print(f"Partitioning document: {file_path}")

    try:
        elements = partition_pdf(
            filename=file_path,
            strategy="hi_res",
            infer_table_structure=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )
    except Exception as exc:
        if "tesseract" not in str(exc).lower():
            raise
        logger.warning("Tesseract binary not found for hi_res; falling back to strategy='fast'.")
        elements = partition_pdf(
            filename=file_path,
            strategy="fast",
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )

    print(f"Extracted {len(elements)} elements")
    return elements


def create_chunks_by_title(elements):
    """Create intelligent chunks using title-based strategy."""
    from unstructured.chunking.title import chunk_by_title

    print("Creating smart chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )

    print(f"Created {len(chunks)} chunks")
    return chunks


def _collect_page_numbers(chunk) -> List[int]:
    pages: set[int] = set()
    meta = getattr(chunk, "metadata", None)
    if meta is None:
        return []

    direct_page = getattr(meta, "page_number", None)
    if isinstance(direct_page, int):
        pages.add(direct_page)

    for element in getattr(meta, "orig_elements", []) or []:
        el_meta = getattr(element, "metadata", None)
        p = getattr(el_meta, "page_number", None)
        if isinstance(p, int):
            pages.add(p)

    return sorted(pages)


def separate_content_types(chunk):
    """Analyze what types of content are in a chunk."""
    content_data = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
        "page_numbers": _collect_page_numbers(chunk),
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)

            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(element.metadata, "image_base64"):
                    if element.metadata.image_base64:
                        content_data["types"].append("image")
                        content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(set(content_data["types"]))
    return content_data


def _build_deterministic_fallback(
    text: str,
    tables: List[str],
    ocr_text: str,
    images: List[str],
) -> str:
    """Preserve all extracted text, OCR text, and tables instead of losing content on LLM failure."""
    parts = [p.strip() for p in (text, ocr_text) if p and p.strip()]
    if tables:
        parts.append("TABLES:\n" + "\n\n".join(tables))
    if not parts and images:
        return f"[Contains {len(images)} image(s) — Tesseract OCR returned no text]"
    return "\n\n".join(parts)


def create_ai_enhanced_summary(
    text: str,
    tables: List[str],
    images: List[str],
    provider: str = "api",
    ocr_text: str = "",
) -> str:
    """Create AI-enhanced summary using Tesseract OCR text (both modes) + optional local vision."""
    extracted_ocr = ocr_text if ocr_text else extract_ocr_from_images(images)

    prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:
TEXT CONTENT:
{text}

"""
    if extracted_ocr:
        prompt_text += f"IMAGE OCR TEXT (Tesseract):\n{extracted_ocr}\n\n"

    if tables:
        prompt_text += "TABLES:\n"
        for i, table in enumerate(tables):
            prompt_text += f"Table {i + 1}:\n{table}\n\n"

    prompt_text += """YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from text, OCR text, and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams, patterns, OCR text in images)
5. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""

    try:
        if provider == "local" and images:
            message_content = [{"type": "text", "text": prompt_text}]
            for image_base64 in images:
                message_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                    }
                )
            return invoke_multimodal(message_content, provider="local")

        # API mode uses Tesseract OCR text + Groq text LLM (no vision dependency)
        return get_llm(provider=provider, vision=False).invoke(prompt_text).content

    except Exception as e:
        logger.warning("AI summary failed (%s); preserving raw + OCR + table text.", e)
        return _build_deterministic_fallback(text, tables, extracted_ocr, images)


def summarise_chunks(
    chunks,
    source_name: str = "uploaded.pdf",
    provider: str = "api",
) -> List[Document]:
    """Process all chunks with Tesseract OCR and AI Summaries."""
    print("Processing chunks with Tesseract OCR & AI Summaries...")

    langchain_documents: List[Document] = []

    for i, chunk in enumerate(chunks):
        content_data = separate_content_types(chunk)
        ocr_text = extract_ocr_from_images(content_data["images"])

        if content_data["tables"] or content_data["images"]:
            enhanced_content = create_ai_enhanced_summary(
                content_data["text"],
                content_data["tables"],
                content_data["images"],
                provider=provider,
                ocr_text=ocr_text,
            )
        else:
            enhanced_content = content_data["text"]

        chunk_id = f"{source_name}::chunk_{i + 1}"
        doc = Document(
            page_content=enhanced_content,
            metadata={
                "chunk_id": chunk_id,
                "source": source_name,
                "page_numbers": content_data["page_numbers"],
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "ocr_text": ocr_text,
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                ),
            },
        )
        langchain_documents.append(doc)

    print(f"Processed {len(langchain_documents)} chunks")
    return langchain_documents


def _fallback_extract_pdf_documents(
    path_obj: Path,
    source_name: str,
    provider: str,
) -> List[Document]:
    """Fallback per-page extraction using pypdf + Poppler/Tesseract when unstructured yields 0 elements."""
    from pypdf import PdfReader

    _ensure_ocr_paths()
    reader = PdfReader(str(path_obj))
    page_images: list = []
    try:
        from pdf2image import convert_from_path

        page_images = convert_from_path(str(path_obj))
    except Exception as exc:
        logger.warning("pdf2image fallback skipped: %s", exc)

    docs: List[Document] = []
    for idx, page in enumerate(reader.pages):
        page_num = idx + 1
        raw_text = (page.extract_text() or "").strip()
        images_b64: List[str] = []

        if idx < len(page_images) and len(raw_text) < 80:
            buf = io.BytesIO()
            page_images[idx].save(buf, format="JPEG")
            images_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))

        ocr_text = extract_ocr_from_images(images_b64) if images_b64 else ""
        if not raw_text and not ocr_text and not images_b64:
            continue

        if images_b64:
            enhanced = create_ai_enhanced_summary(
                raw_text,
                [],
                images_b64,
                provider=provider,
                ocr_text=ocr_text,
            )
        else:
            enhanced = raw_text

        if not enhanced.strip():
            continue

        docs.append(
            Document(
                page_content=enhanced,
                metadata={
                    "chunk_id": f"{source_name}::chunk_{len(docs) + 1}",
                    "source": source_name,
                    "page_numbers": [page_num],
                    "original_content": json.dumps(
                        {
                            "raw_text": raw_text,
                            "ocr_text": ocr_text,
                            "tables_html": [],
                            "images_base64": images_b64,
                        }
                    ),
                },
            )
        )
    return docs


def ingest_pdf(
    file_path: Path | str,
    provider: str = "api",
    source_name: str | None = None,
) -> List[Document]:
    """Run the complete multimodal PDF ingestion pipeline from multi_modal_rag.ipynb."""
    path_obj = Path(file_path)
    resolved_source = source_name or path_obj.name
    elements = partition_document(str(path_obj))
    chunks = create_chunks_by_title(elements) if elements else []
    docs = summarise_chunks(chunks, source_name=resolved_source, provider=provider) if chunks else []
    if not docs:
        logger.warning("Unstructured returned 0 chunks for %s; using pypdf/Poppler fallback.", resolved_source)
        docs = _fallback_extract_pdf_documents(path_obj, resolved_source, provider)
    return docs

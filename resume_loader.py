import os
import fitz  # PyMuPDF
import ollama
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

OCR_MODEL = "glm-ocr:latest"  # PLEASE DO NOT CHANGE THIS: qwen3.5 is a text model and will crash if you give it images!
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def pdf_page_to_bytes(page, dpi=150):
    """Renders a PyMuPDF page to PNG bytes."""
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    return pix.tobytes("png")


def ocr_image_bytes(image_bytes, filename, label=""):
    """Sends image bytes to glm-ocr and returns extracted text."""
    try:
        response = ollama.chat(
            model=OCR_MODEL,
            messages=[{
                "role": "user",
                "content": "Text Recognition:",
                "images": [image_bytes]
            }]
        )
        return response["message"]["content"]
    except Exception as e:
        print(f"  [OCR Error] {filename} {label}: {e}")
        return ""


# ─────────────────────────────────────────
# PDF loaders
# ─────────────────────────────────────────

from langchain_community.document_loaders import PyMuPDFLoader

def load_pdf_text(file_path, filename):
    """Fast text extraction using PyMuPDFLoader (preserves resume column layouts much better than PyPDFLoader)."""
    docs = []
    try:
        loader = PyMuPDFLoader(file_path)
        pages = loader.load()
        for page in pages:
            if page.page_content.strip():
                docs.append(page)
        print(f"  [Text] Extracted {len(docs)} pages from {filename}")
    except Exception as e:
        print(f"  [Text Error] {filename}: {e}")
    return docs


def load_pdf_ocr(file_path, filename):
    """OCR-based extraction using glm-ocr for each PDF page as an image. Includes DPI fallback for large pages."""
    docs = []
    try:
        pdf_doc = fitz.open(file_path)
        page_count = len(pdf_doc)
        for i in range(page_count):
            page = pdf_doc[i]
            print(f"  [OCR] {filename} - page {i + 1}/{page_count}...")
            
            # Try at 150 DPI, fallback to lower if model crashes (GGML_ASSERT)
            text = ""
            for dpi in [150, 100, 72]:
                try:
                    image_bytes = pdf_page_to_bytes(page, dpi=dpi)
                    text = ocr_image_bytes(image_bytes, filename, label=f"page {i + 1} (dpi={dpi})")
                    if text:  # Success
                        break
                except Exception as e:
                    print(f"  [OCR Warning] Failed at {dpi} DPI, trying lower resolution...")
            
            if text and text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": filename, "page": i + 1}
                ))
        pdf_doc.close()
        print(f"  Done: {filename} ({page_count} pages, {len(docs)} with content)")
    except Exception as e:
        print(f"  [OCR Error] {filename}: {e}")
    return docs


# ─────────────────────────────────────────
# Image loader
# ─────────────────────────────────────────

def load_image_ocr(file_path, filename):
    """Reads an image file and runs glm-ocr on it directly."""
    docs = []
    try:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
        print(f"  [OCR] Image: {filename}...")
        text = ocr_image_bytes(image_bytes, filename)
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": filename, "page": 1}
            ))
            print(f"  Done: {filename}")
        else:
            print(f"  [Warning] No text extracted from {filename}")
    except Exception as e:
        print(f"  [Image Error] {filename}: {e}")
    return docs


# ─────────────────────────────────────────
# Main loader
# ─────────────────────────────────────────

def load_resumes(directory_path="resumes", mode="text"):
    """
    Loads all resumes (PDFs and images) from the directory.

    Args:
        directory_path (str): Folder containing resume files.
        mode (str): 'text' for fast PyPDF extraction, 'ocr' for glm-ocr.

    Returns:
        list: Langchain Document objects.
    """
    documents = []

    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        return documents

    files = os.listdir(directory_path)
    if not files:
        print("No files found in resumes directory.")
        return documents

    for filename in files:
        file_path = os.path.join(directory_path, filename)
        ext = os.path.splitext(filename)[1].lower()

        if ext == ".pdf":
            if mode == "ocr":
                documents.extend(load_pdf_ocr(file_path, filename))
            else:
                documents.extend(load_pdf_text(file_path, filename))
        elif ext in SUPPORTED_IMAGE_EXTS:
            # Images always use OCR regardless of mode
            documents.extend(load_image_ocr(file_path, filename))
        else:
            print(f"  [Skip] Unsupported file type: {filename}")

    print(f"\nTotal pages/items loaded: {len(documents)}")
    return documents

from pathlib import Path
from typing import List, Tuple
from functools import lru_cache

from pypdf import PdfReader
import pdfplumber
from pdf2image import convert_from_path
import pytesseract
from tabulate import tabulate

from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding

from .weaviate_store import COLLECTION

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)

@lru_cache(maxsize=1)
def get_embedder():
    return TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

def read_pdf_text(path: str) -> List[Tuple[int, str]]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i + 1, text))
    return pages

def read_pdf_tables(path: str) -> List[Tuple[int, str]]:
    out = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            tables = page.extract_tables() or []
            for t in tables:
                # convert table (list of rows) to markdown-like text
                table_txt = tabulate(t, tablefmt="github")
                out.append((i + 1, f"[TABLE]\n{table_txt}"))
    return out

def read_pdf_ocr(path: str) -> List[Tuple[int, str]]:
    # OCR every page image
    out = []
    images = convert_from_path(path, dpi=200)
    for i, img in enumerate(images):
        txt = (pytesseract.image_to_string(img) or "").strip()
        if txt:
            out.append((i + 1, f"[OCR]\n{txt}"))
    return out

def ingest_folder(client, folder: str) -> int:
    p = Path(folder)
    pdfs = list(p.rglob("*.pdf"))
    col = client.collections.get(COLLECTION)

    total = 0
    embedder = get_embedder()

    for pdf in pdfs:
        items = []
        items += read_pdf_text(str(pdf))
        items += read_pdf_tables(str(pdf))
        items += read_pdf_ocr(str(pdf))

        for page_no, content in items:
            chunks = splitter.split_text(content)
            vectors = list(embedder.embed(chunks))

            with col.batch.dynamic() as batch:
                for chunk, vec in zip(chunks, vectors):
                    batch.add_object(
                        properties={"text": chunk, "source": pdf.name, "page": page_no},
                        vector=vec,
                    )
                    total += 1

    return total

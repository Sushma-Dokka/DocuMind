"""File ingestion: parsing, OCR, chunking, metadata, persistence and deduplication."""
from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import chromadb
import numpy as np
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image, ImageOps
from pypdf import PdfReader

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
COLLECTION_NAME = "documents"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | TEXT_EXTENSIONS | {".pdf"}
MIN_OCR_CHARS = 10  # fewer characters than this counts as "OCR found nothing"
MAX_IMAGE_SIDE = 2500  # larger images are downscaled to keep OCR fast on CPU
BATCH_SIZE = 256

OcrFunction = Callable[[np.ndarray], str]
VisionFunction = Callable[[str], str]  # receives a base64 PNG data URL


class IngestError(Exception):
    """A problem with one file, with a message that is safe to show in the UI."""


@dataclass
class IngestResult:
    """Outcome of indexing a single file."""

    filename: str
    status: str  # "indexed" | "replaced" | "skipped" | "error"
    message: str
    chunks: int = 0
    warnings: list[str] = field(default_factory=list)


def build_embeddings() -> Embeddings:
    """Load the local BGE model (downloaded once, then cached by HuggingFace)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": QUERY_INSTRUCTION},
    )


def build_ocr() -> OcrFunction:
    """Load EasyOCR (English) on CPU and return a function: image array -> text."""
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def run(image: np.ndarray) -> str:
        return "\n".join(reader.readtext(image, detail=0, paragraph=True)).strip()

    return run


# --------------------------------------------------------------------------- parsing

def safe_filename(name: str) -> str:
    """Strip directories and square brackets (brackets would break citation syntax)."""
    base = Path(name.replace("\\", "/")).name
    return base.replace("[", "(").replace("]", ")")


def parse_text(data: bytes) -> str:
    """Decode a .txt/.md file, tolerating common encodings and rejecting binaries."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data:
        raise IngestError("This looks like a binary file, not plain text.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def parse_pdf(data: bytes) -> tuple[list[tuple[int, str]], list[str]]:
    """Return ([(page_number, text)], warnings). Page numbers start at 1."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("The PDF is password-protected. Remove the password and retry.")
        total = len(reader.pages)
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"Could not open the PDF (corrupt or unsupported): {exc}") from exc

    pages: list[tuple[int, str]] = []
    failed: list[int] = []
    for number in range(1, total + 1):
        try:
            text = (reader.pages[number - 1].extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            pages.append((number, text))
        else:
            failed.append(number)

    if not pages:
        raise IngestError(
            "No extractable text. The PDF is empty or scanned. "
            "Export its pages as PNG/JPG and upload those so OCR can read them."
        )
    warnings = []
    if failed:
        shown = ", ".join(map(str, failed[:10])) + ("..." if len(failed) > 10 else "")
        warnings.append(f"{len(failed)} of {total} pages had no text and were skipped: {shown}")
    return pages, warnings


def load_image(data: bytes) -> Image.Image:
    """Open an image, apply EXIF rotation, flatten transparency onto white, downscale."""
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        rgba = image.convert("RGBA")
    except Exception as exc:
        raise IngestError(f"Unreadable or corrupt image: {exc}") from exc
    canvas = Image.new("RGBA", rgba.size, "white")
    canvas.alpha_composite(rgba)
    result = canvas.convert("RGB")
    result.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return result


def is_blank(image: Image.Image) -> bool:
    """True when the picture is (almost) a single flat colour."""
    low, high = image.convert("L").getextrema()
    return high - low < 8


def extract_image_text(
    data: bytes,
    ocr: Optional[OcrFunction],
    vision: Optional[VisionFunction],
) -> tuple[str, str, list[str]]:
    """Return (text, extraction_method, warnings) using OCR, then optional Vision."""
    image = load_image(data)
    if is_blank(image):
        raise IngestError("The image is blank, so there is nothing to index.")

    warnings: list[str] = []
    text = ""
    if ocr is not None:
        try:
            text = ocr(np.array(image))
        except Exception as exc:
            warnings.append(f"OCR failed: {exc}")
    else:
        warnings.append("OCR is unavailable.")
    if len(text) >= MIN_OCR_CHARS:
        return text, "ocr", warnings

    if vision is not None:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        try:
            described = vision(url).strip()
        except Exception as exc:
            warnings.append(f"Vision fallback failed: {exc}")
        else:
            if described and "NO_CONTENT" not in described:
                return described, "vision", warnings

    if text:  # very short OCR output (e.g. a single code) is still worth indexing
        return text, "ocr", warnings
    hint = "" if vision else " For charts or diagrams, enable the Vision fallback in the sidebar."
    raise IngestError(" ".join(["No readable text found in the image." + hint, *warnings]))


# --------------------------------------------------------------------------- storage

class DocumentStore:
    """Thin wrapper around a persistent Chroma collection using cosine similarity."""

    def __init__(self, embeddings: Embeddings, persist_dir: str = "./chroma_db") -> None:
        self.embeddings = embeddings
        self.client = chromadb.PersistentClient(
            path=persist_dir, settings=Settings(anonymized_telemetry=False)
        )
        self.revision = 0  # bumped on every write so the BM25 index knows to rebuild
        self._open()

    def _open(self) -> None:
        self.vectorstore = Chroma(
            client=self.client,
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def get(self, where: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        return self.vectorstore.get(where=where, include=["documents", "metadatas"])

    def all_chunks(self) -> list[Document]:
        raw = self.get()
        return [
            Document(page_content=text, metadata=meta, id=chunk_id)
            for chunk_id, text, meta in zip(raw["ids"], raw["documents"], raw["metadatas"])
        ]

    def stats(self) -> tuple[list[str], int]:
        """Return (sorted indexed filenames, total chunk count)."""
        metadatas = self.vectorstore.get(include=["metadatas"])["metadatas"]
        return sorted({m["source"] for m in metadatas}), len(metadatas)

    def delete_file(self, name: str) -> None:
        """Remove every chunk that came from one file."""
        ids = self.get({"source": name})["ids"]
        if ids:
            self.vectorstore.delete(ids=ids)
            self.revision += 1

    def clear(self) -> None:
        self.client.delete_collection(COLLECTION_NAME)
        self._open()
        self.revision += 1

    def ingest(
        self,
        filename: str,
        data: bytes,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        ocr: Optional[OcrFunction] = None,
        vision: Optional[VisionFunction] = None,
    ) -> IngestResult:
        """Index one file. Never raises: problems are reported in the result."""
        name = safe_filename(filename)
        try:
            return self._ingest(name, data, chunk_size, chunk_overlap, ocr, vision)
        except IngestError as exc:
            return IngestResult(name, "error", str(exc))
        except Exception as exc:  # last-resort guard so one file cannot crash the app
            return IngestResult(name, "error", f"Unexpected error: {exc}")

    def _ingest(
        self,
        name: str,
        data: bytes,
        chunk_size: int,
        chunk_overlap: int,
        ocr: Optional[OcrFunction],
        vision: Optional[VisionFunction],
    ) -> IngestResult:
        extension = Path(name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise IngestError(f"Unsupported file type: {extension or 'none'}")
        if not data:
            raise IngestError("The file is empty.")
        if chunk_overlap >= chunk_size:
            raise IngestError("Chunk overlap must be smaller than chunk size.")

        file_hash = hashlib.sha256(data).hexdigest()[:16]
        settings_key = f"{chunk_size}-{chunk_overlap}"

        # Deduplicate before any expensive parsing or OCR.
        same_content = self.get({"file_hash": file_hash})["metadatas"]
        if same_content:
            existing = same_content[0]
            if existing["source"] != name:
                return IngestResult(
                    name, "skipped", f"Identical content is already indexed as {existing['source']}."
                )
            if existing["settings"] == settings_key:
                return IngestResult(name, "skipped", "Already indexed.")

        # Parse into (text, extra_metadata) units.
        warnings: list[str] = []
        units: list[tuple[str, dict[str, Any]]] = []
        if extension == ".pdf":
            pages, warnings = parse_pdf(data)
            units = [(text, {"page": number, "media_type": "text"}) for number, text in pages]
        elif extension in IMAGE_EXTENSIONS:
            text, method, warnings = extract_image_text(data, ocr, vision)
            units = [(text, {"media_type": "image", "extraction": method})]
        else:
            units = [(parse_text(data), {"media_type": "text"})]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        documents: list[Document] = []
        for text, extra in units:
            for piece in splitter.split_text(text):
                index = len(documents)
                chunk_id = f"{file_hash}-{settings_key}-{index}"
                metadata = {
                    "source": name,
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                    "file_hash": file_hash,
                    "settings": settings_key,
                    **extra,
                }
                documents.append(Document(page_content=piece, metadata=metadata))
        if not documents:
            raise IngestError("The file contains no text to index.")

        # Write new chunks first, then drop stale ones, so a failure loses nothing.
        old_ids = set(self.get({"source": name})["ids"])
        new_ids = [d.metadata["chunk_id"] for d in documents]
        for start in range(0, len(documents), BATCH_SIZE):
            self.vectorstore.add_documents(
                documents[start : start + BATCH_SIZE], ids=new_ids[start : start + BATCH_SIZE]
            )
        stale = list(old_ids - set(new_ids))
        if stale:
            self.vectorstore.delete(ids=stale)
        self.revision += 1

        status = "replaced" if old_ids else "indexed"
        return IngestResult(
            name, status, f"{status.title()} {len(documents)} chunk(s).", len(documents), warnings
        )

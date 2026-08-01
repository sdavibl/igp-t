"""Indexação incremental dos PDFs de press_releases em um vector store Chroma."""

import json
from pathlib import Path
from typing import Callable, Optional

import fitz
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    INDEX_DIR,
    MANIFEST_PATH,
    PDF_DIR,
)

ProgressCallback = Optional[Callable[[int, int, str], None]]


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def get_vectorstore() -> Chroma:
    INDEX_DIR.mkdir(exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(INDEX_DIR),
    )


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def _save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}-{int(stat.st_mtime)}"


def _extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    pages = []
    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                pages.append((i + 1, text))
    return pages


def _split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Divide o texto em pedaços de tamanho aproximado, tentando quebrar em
    limites naturais (parágrafo, frase, espaço) em vez de cortar no meio de palavras."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            boundary = max(
                text.rfind("\n\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("\n", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def _build_documents(pdf_path: Path) -> list[Document]:
    documents = []
    for page_num, page_text in _extract_pages(pdf_path):
        for chunk in _split_text(page_text):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": pdf_path.name, "page": page_num},
                )
            )
    return documents


def sync_index(progress_callback: ProgressCallback = None) -> dict:
    """Atualiza o índice incrementalmente: adiciona PDFs novos, reprocessa os
    que mudaram (por tamanho/data de modificação) e remove os que sumiram da
    pasta. PDFs inalterados não são reembeddados."""
    vectorstore = get_vectorstore()
    manifest = _load_manifest()

    current_files = sorted(PDF_DIR.glob("*.pdf"))
    current_names = {f.name for f in current_files}

    removed = [name for name in manifest if name not in current_names]
    for name in removed:
        vectorstore.delete(where={"source": name})
        del manifest[name]

    to_process = [f for f in current_files if manifest.get(f.name) != _fingerprint(f)]

    stats = {
        "added": 0,
        "updated": 0,
        "removed": len(removed),
        "skipped": len(current_files) - len(to_process),
    }

    for i, pdf_path in enumerate(to_process):
        if progress_callback:
            progress_callback(i, len(to_process), pdf_path.name)

        is_update = pdf_path.name in manifest
        if is_update:
            vectorstore.delete(where={"source": pdf_path.name})

        documents = _build_documents(pdf_path)
        if documents:
            ids = [f"{pdf_path.name}::{j}" for j in range(len(documents))]
            vectorstore.add_documents(documents, ids=ids)

        manifest[pdf_path.name] = _fingerprint(pdf_path)
        stats["updated" if is_update else "added"] += 1

    _save_manifest(manifest)

    if progress_callback and to_process:
        progress_callback(len(to_process), len(to_process), "")

    return stats


if __name__ == "__main__":
    def _print_progress(i: int, total: int, name: str) -> None:
        if name:
            print(f"[{i + 1}/{total}] {name}")

    result = sync_index(_print_progress)
    print(result)

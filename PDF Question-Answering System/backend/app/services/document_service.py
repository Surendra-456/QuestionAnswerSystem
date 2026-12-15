import asyncio
import json
import logging
import os
import re
import threading
import uuid
from pathlib import Path

from app.core.config import Settings
from app.schemas.chat_schema import UploadResponse
from app.services.embedding_service import EmbeddingService
from app.services.errors import (
    DocumentProcessingError,
    InvalidPDFError,
    ScannedPDFError,
)
from app.services.pdf_service import PDFService

logger = logging.getLogger(__name__)


class DocumentStore:
    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def set_status(self, document_id: str, status: str, filename: str) -> None:
        with self._lock:
            records = self._read()
            records[document_id] = {"status": status, "filename": filename}
            temporary_path = self.registry_path.with_suffix(".tmp")
            temporary_path.write_text(
                json.dumps(records, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary_path, self.registry_path)

    def get(self, document_id: str) -> dict[str, str] | None:
        with self._lock:
            return self._read().get(document_id)

    def _read(self) -> dict[str, dict[str, str]]:
        if not self.registry_path.exists():
            return {}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.exception("Unable to read document registry")
            raise DocumentProcessingError("Document registry is unavailable.") from exc
        if not isinstance(data, dict):
            raise DocumentProcessingError("Document registry has an invalid format.")
        return data


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        pdf_service: PDFService,
        embedding_service: EmbeddingService,
        document_store: DocumentStore,
    ) -> None:
        self.settings = settings
        self.pdf_service = pdf_service
        self.embedding_service = embedding_service
        self.document_store = document_store

    async def process_upload(self, filename: str, content: bytes) -> UploadResponse:
        document_id = str(uuid.uuid4())
        safe_filename = self._sanitize_filename(filename)
        if Path(safe_filename).suffix.lower() != ".pdf":
            raise InvalidPDFError("Only PDF files are accepted.")
        try:
            chunks = await asyncio.to_thread(
                self.pdf_service.extract_chunks,
                content,
                document_id,
            )
            if not chunks:
                raise ScannedPDFError(
                    "No selectable text was found. Scanned or image-only PDFs "
                    "are not supported."
                )

            self.document_store.set_status(document_id, "processing", safe_filename)
            upload_path = self.settings.uploads_dir / f"{document_id}.pdf"
            await asyncio.to_thread(upload_path.write_bytes, content)
            await asyncio.to_thread(
                self.embedding_service.index_documents,
                document_id,
                chunks,
            )
            self.document_store.set_status(document_id, "completed", safe_filename)
            return UploadResponse(document_id=document_id, status="completed")
        except (InvalidPDFError, ScannedPDFError):
            raise
        except Exception as exc:
            logger.exception("Failed to process document %s", document_id)
            self.document_store.set_status(document_id, "failed", safe_filename)
            raise DocumentProcessingError("Failed to extract or index the PDF.") from exc

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        basename = Path(filename.replace("\\", "/")).name
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", basename).strip("._")
        return sanitized[:120] or "document.pdf"

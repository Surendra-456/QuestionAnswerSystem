import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings
from app.services.errors import InvalidPDFError


class PDFService:
    def __init__(self, settings: Settings) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            add_start_index=True,
        )

    def extract_chunks(self, content: bytes, document_id: str) -> list[Document]:
        if not content or b"%PDF-" not in content[:1024]:
            raise InvalidPDFError("The uploaded file is not a valid PDF.")

        try:
            with fitz.open(stream=content, filetype="pdf") as pdf:
                pages = [
                    (
                        page_number,
                        " ".join(page.get_text("text").split()),
                    )
                    for page_number, page in enumerate(pdf, start=1)
                ]
        except (fitz.FileDataError, RuntimeError, ValueError) as exc:
            raise InvalidPDFError("The uploaded PDF is corrupted or unreadable.") from exc

        if not any(text.strip() for _, text in pages):
            return []

        chunks: list[Document] = []
        for page_number, text in pages:
            page_chunks = self.splitter.create_documents(
                [text],
                metadatas=[{"document_id": document_id, "page": page_number}],
            )
            chunks.extend(chunk for chunk in page_chunks if chunk.page_content.strip())
        return chunks

import fitz
import pytest

from app.core.config import Settings
from app.services.errors import InvalidPDFError
from app.services.pdf_service import PDFService


def make_pdf(page_text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 750), page_text, fontsize=10)
    data = document.tobytes()
    document.close()
    return data


def test_pdf_extraction_preserves_one_based_page_number() -> None:
    service = PDFService(Settings())
    chunks = service.extract_chunks(make_pdf("A short statement on page one."), "doc-1")
    assert len(chunks) == 1
    assert chunks[0].metadata["page"] == 1
    assert "short statement" in chunks[0].page_content


def test_pdf_chunking_uses_configured_size_and_overlap() -> None:
    settings = Settings(chunk_size=100, chunk_overlap=20)
    service = PDFService(settings)
    text = " ".join(f"word{i}" for i in range(120))
    chunks = service.extract_chunks(make_pdf(text), "doc-1")
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= settings.chunk_size for chunk in chunks)
    assert all(chunk.metadata["page"] == 1 for chunk in chunks)
    assert chunks[0].page_content.split()[-1] in chunks[1].page_content.split()


def test_pdf_rejects_non_pdf_bytes() -> None:
    service = PDFService(Settings())
    with pytest.raises(InvalidPDFError):
        service.extract_chunks(b"not a pdf", "doc-1")


def test_pdf_reports_no_extractable_text() -> None:
    service = PDFService(Settings())
    image_only_like_pdf = fitz.open()
    image_only_like_pdf.new_page()
    content = image_only_like_pdf.tobytes()
    image_only_like_pdf.close()
    assert service.extract_chunks(content, "doc-1") == []

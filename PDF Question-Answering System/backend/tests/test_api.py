from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.chat_schema import AskResponse, Source, UploadResponse
from app.services.document_service import InvalidPDFError, ScannedPDFError
from app.services.rag_service import DocumentNotFoundError, NOT_FOUND_ANSWER


class FakeDocumentService:
    def __init__(self) -> None:
        self.error: Exception | None = None

    async def process_upload(self, filename: str, content: bytes) -> UploadResponse:
        if self.error:
            raise self.error
        return UploadResponse(document_id="document-123", status="completed")


class FakeRAGService:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.response = AskResponse(
            answer="The document describes the policy.",
            sources=[Source(page=2, text="The policy is described here.")],
        )

    async def ask(self, document_id: str, question: str) -> AskResponse:
        if self.error:
            raise self.error
        return self.response


def make_client() -> tuple[TestClient, FakeDocumentService, FakeRAGService]:
    application = create_app()
    document_service = FakeDocumentService()
    rag_service = FakeRAGService()
    application.state.document_service = document_service
    application.state.rag_service = rag_service
    return TestClient(application), document_service, rag_service


def test_health_endpoint() -> None:
    client, _, _ = make_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_returns_document_id_and_status() -> None:
    client, _, _ = make_client()
    response = client.post(
        "/api/upload",
        files={"file": ("sample.pdf", b"%PDF-1.7 content", "application/pdf")},
    )
    assert response.status_code == 200
    assert response.json() == {"document_id": "document-123", "status": "completed"}


def test_upload_rejects_invalid_pdf() -> None:
    client, document_service, _ = make_client()
    document_service.error = InvalidPDFError("The uploaded file is not a valid PDF.")
    response = client.post(
        "/api/upload",
        files={"file": ("sample.pdf", b"not a pdf", "application/pdf")},
    )
    assert response.status_code == 415
    assert "not a valid PDF" in response.json()["detail"]


def test_upload_rejects_files_over_configured_size() -> None:
    client, _, _ = make_client()
    client.app.state.settings.max_upload_size_bytes = 8
    response = client.post(
        "/api/upload",
        files={"file": ("sample.pdf", b"%PDF-1234", "application/pdf")},
    )
    assert response.status_code == 413


def test_upload_reports_scanned_pdf() -> None:
    client, document_service, _ = make_client()
    document_service.error = ScannedPDFError("No selectable text was found.")
    response = client.post(
        "/api/upload",
        files={"file": ("scan.pdf", b"%PDF-1.7", "application/pdf")},
    )
    assert response.status_code == 422


def test_ask_returns_answer_and_page_sources() -> None:
    client, _, _ = make_client()
    response = client.post(
        "/api/ask",
        json={"document_id": "document-123", "question": "What is the policy?"},
    )
    assert response.status_code == 200
    assert response.json()["sources"][0]["page"] == 2
    assert response.json()["answer"] == "The document describes the policy."


def test_ask_returns_404_for_missing_document() -> None:
    client, _, rag_service = make_client()
    rag_service.error = DocumentNotFoundError("Document not found.")
    response = client.post(
        "/api/ask",
        json={"document_id": "missing", "question": "What is this about?"},
    )
    assert response.status_code == 404


def test_ask_rejects_blank_question() -> None:
    client, _, _ = make_client()
    response = client.post(
        "/api/ask",
        json={"document_id": "document-123", "question": "  "},
    )
    assert response.status_code == 422


def test_ask_returns_exact_fallback_when_evidence_is_unavailable() -> None:
    client, _, rag_service = make_client()
    rag_service.response = AskResponse(answer=NOT_FOUND_ANSWER, sources=[])
    response = client.post(
        "/api/ask",
        json={"document_id": "document-123", "question": "Unsupported question"},
    )
    assert response.status_code == 200
    assert response.json() == {"answer": NOT_FOUND_ANSWER, "sources": []}

import asyncio

from langchain_core.documents import Document

from app.core.config import Settings
from app.services.document_service import DocumentStore
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import (
    NOT_FOUND_ANSWER,
    GroundedAnswer,
    RAGService,
)


def make_service(tmp_path) -> RAGService:
    store = DocumentStore(tmp_path / "documents.json")
    store.set_status("doc-1", "completed", "sample.pdf")
    return RAGService(
        settings=Settings(storage_dir=tmp_path),
        embedding_service=EmbeddingService(Settings(storage_dir=tmp_path)),
        document_store=store,
    )


def test_answer_includes_page_source_from_retrieved_excerpt(tmp_path, monkeypatch) -> None:
    service = make_service(tmp_path)
    excerpt = Document(
        page_content="The retention period is seven years.",
        metadata={"page": 3},
    )
    monkeypatch.setattr(service, "_retrieve", lambda *_: [excerpt])

    async def generate_answer(context: str, question: str) -> GroundedAnswer:
        assert "[Page 3]" in context
        assert "retention period" in question
        return GroundedAnswer(answer="The retention period is seven years.")

    monkeypatch.setattr(service, "_generate_answer", generate_answer)
    response = asyncio.run(service.ask("doc-1", "What is the retention period?"))

    assert response.answer == "The retention period is seven years."
    assert response.sources[0].page == 3
    assert response.sources[0].text == excerpt.page_content


def test_unsupported_answer_has_exact_fallback_and_no_sources(tmp_path, monkeypatch) -> None:
    service = make_service(tmp_path)
    excerpt = Document(page_content="The PDF discusses retention.", metadata={"page": 1})
    monkeypatch.setattr(service, "_retrieve", lambda *_: [excerpt])

    async def generate_answer(context: str, question: str) -> GroundedAnswer:
        return GroundedAnswer(answer=NOT_FOUND_ANSWER)

    monkeypatch.setattr(service, "_generate_answer", generate_answer)
    response = asyncio.run(service.ask("doc-1", "What is the author's shoe size?"))

    assert response.answer == NOT_FOUND_ANSWER
    assert response.sources == []

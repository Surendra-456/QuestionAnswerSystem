import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ask import router as ask_router
from app.api.upload import router as upload_router
from app.core.config import get_settings
from app.services.document_service import DocumentService, DocumentStore
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import PDFService
from app.services.rag_service import RAGService

logging.basicConfig(level=logging.INFO)


def create_app() -> FastAPI:
    settings = get_settings()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title="PDF Question-Answering API",
        version="1.0.0",
        description="Ask questions grounded in a single uploaded PDF.",
    )
    application.state.settings = settings
    document_store = DocumentStore(settings.document_registry_path)
    embedding_service = EmbeddingService(settings)
    application.state.document_service = DocumentService(
        settings=settings,
        pdf_service=PDFService(settings),
        embedding_service=embedding_service,
        document_store=document_store,
    )
    application.state.rag_service = RAGService(
        settings=settings,
        embedding_service=embedding_service,
        document_store=document_store,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    application.include_router(upload_router)
    application.include_router(ask_router)

    @application.get("/api/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()

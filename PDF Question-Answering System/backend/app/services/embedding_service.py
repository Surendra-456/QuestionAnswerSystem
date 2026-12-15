from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings


class EmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _embeddings(self) -> OpenAIEmbeddings:
        if not self.settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured. Set it in backend/.env."
            )
        return OpenAIEmbeddings(
            api_key=self.settings.openai_api_key,
            model=self.settings.openai_embedding_model,
        )

    def index_documents(self, document_id: str, documents: list[Document]) -> None:
        Chroma.from_documents(
            documents=documents,
            embedding=self._embeddings(),
            collection_name=self.collection_name(document_id),
            persist_directory=str(self.settings.chroma_dir),
        )

    def get_vector_store(self, document_id: str) -> Chroma:
        return Chroma(
            collection_name=self.collection_name(document_id),
            embedding_function=self._embeddings(),
            persist_directory=str(self.settings.chroma_dir),
        )

    @staticmethod
    def collection_name(document_id: str) -> str:
        return f"document_{document_id.replace('-', '_')}"

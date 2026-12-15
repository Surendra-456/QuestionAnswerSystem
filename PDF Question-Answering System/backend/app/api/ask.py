import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.chat_schema import AskRequest, AskResponse
from app.services.errors import RAGProcessingError
from app.services.rag_service import DocumentNotFoundError

router = APIRouter(prefix="/api", tags=["questions"])
logger = logging.getLogger(__name__)


@router.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, request: Request) -> AskResponse:
    try:
        return await request.app.state.rag_service.ask(
            document_id=payload.document_id,
            question=payload.question,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RAGProcessingError as exc:
        logger.exception("Question answering failed")
        raise HTTPException(
            status_code=502,
            detail="The question could not be answered. Check the server logs and try again.",
        ) from exc

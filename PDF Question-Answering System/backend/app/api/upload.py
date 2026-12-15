import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.schemas.chat_schema import UploadResponse
from app.services.errors import DocumentProcessingError, InvalidPDFError, ScannedPDFError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["documents"])


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    content = await file.read(request.app.state.settings.max_upload_size_bytes + 1)
    if len(content) > request.app.state.settings.max_upload_size_bytes:
        raise HTTPException(status_code=413, detail="PDF must be 20 MB or smaller.")

    try:
        return await request.app.state.document_service.process_upload(
            filename=file.filename or "",
            content=content,
        )
    except InvalidPDFError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ScannedPDFError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocumentProcessingError as exc:
        logger.exception("PDF processing failed")
        raise HTTPException(
            status_code=502,
            detail="The PDF could not be processed. Check the server logs and try again.",
        ) from exc

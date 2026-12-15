from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("document_id", "question")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field must not be empty.")
        return value


class Source(BaseModel):
    page: int = Field(ge=1)
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class UploadResponse(BaseModel):
    document_id: str
    status: str

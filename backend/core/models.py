from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AnswerMode = Literal[
    "baseline",
    "rag_only",
    "critic_only",
    "editor_only",
    "critic_editor",
    "rag_critic",
    "rag_editor",
    "full",
]
LLMEngine = Literal["auto", "ollama", "huggingface"]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    engine: LLMEngine | None = None
    eval_mode: AnswerMode | None = None
    strict_engine: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value


class SourceReference(BaseModel):
    source_id: str
    text: str
    url: str = ""
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    model_used: str
    engine_used: str
    eval_mode: AnswerMode
    cached: bool = False
    sources: list[SourceReference] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    validation_passed: bool | None = None
    critic_score: float | None = None
    critic_reasoning: str | None = None
    critic_suggestions: list[str] | None = None
    editor_changed: bool | None = None
    iterations: int = 0
    reasoning_log: list[dict[str, Any]] = Field(default_factory=list)


class AskBatchRequest(BaseModel):
    questions: list[str] = Field(min_length=1, max_length=50)
    engine: LLMEngine | None = None
    eval_mode: AnswerMode | None = None
    strict_engine: bool = False

    @field_validator("questions")
    @classmethod
    def validate_questions(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value or len(value) > 10_000 for value in cleaned):
            raise ValueError(
                "Questions must not be blank or exceed 10000 characters"
            )
        return cleaned


class AskBatchResponse(BaseModel):
    results: list[AskResponse]


class AskEnsembleRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    models: list[str] | None = Field(default=None, min_length=1, max_length=10)
    eval_mode: AnswerMode | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value

    @field_validator("models")
    @classmethod
    def validate_models(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        cleaned = [value.strip().removeprefix("ollama/") for value in values]
        if any(not value for value in cleaned):
            raise ValueError("Model names must not be blank")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Model names must be unique")
        return cleaned


class AnswerVariant(BaseModel):
    model: str
    answer: str
    critic_score: float | None = None
    critic_reasoning: str | None = None


class AskEnsembleResponse(BaseModel):
    question: str
    best_answer: str
    best_model: str
    best_critic_score: float
    variants: list[AnswerVariant]


class KnowledgeBaseEntryCreate(BaseModel):
    content: str = Field(min_length=1, max_length=100_000)
    source_url: str | None = Field(default=None, max_length=2_048)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Content must not be blank")
        return value

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        value = value.strip()
        if not value.startswith(("http://", "https://")):
            raise ValueError("source_url must be an HTTP(S) URL")
        return value


class KnowledgeBaseEntryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    content: str
    source_url: str | None = None


class KnowledgeBaseImportResponse(BaseModel):
    added: int
    skipped: int
    errors: list[str] = Field(default_factory=list)
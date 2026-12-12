from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.core.models import (
    AnswerVariant,
    AskBatchRequest,
    AskBatchResponse,
    AskEnsembleRequest,
    AskEnsembleResponse,
    AskRequest,
    AskResponse,
)
from backend.db.session import get_db
from backend.services.pipeline import assistant_pipeline

router = APIRouter(tags=["assistant"])


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    session: AsyncSession = Depends(get_db),
) -> AskResponse:
    return await assistant_pipeline.answer(request, session)


@router.post("/ask/batch", response_model=AskBatchResponse)
async def ask_batch(
    request: AskBatchRequest,
    session: AsyncSession = Depends(get_db),
) -> AskBatchResponse:
    results = []
    for question in request.questions:
        results.append(
            await assistant_pipeline.answer(
                AskRequest(
                    question=question,
                    engine=request.engine,
                    eval_mode=request.eval_mode,
                    strict_engine=request.strict_engine,
                ),
                session,
            )
        )
    return AskBatchResponse(results=results)


@router.post("/ask/ensemble", response_model=AskEnsembleResponse)
async def ask_ensemble(
    request: AskEnsembleRequest,
    session: AsyncSession = Depends(get_db),
) -> AskEnsembleResponse:
    models = request.models or get_settings().ensemble_models_list
    if not models:
        models = [get_settings().LLM_MODEL]

    variants = []
    for model_name in models:
        result = await assistant_pipeline.answer(
            AskRequest(
                question=request.question,
                engine="ollama",
                eval_mode=request.eval_mode or "rag_critic",
            ),
            session,
            model_name=model_name,
        )
        variants.append(
            AnswerVariant(
                model=result.model_used,
                answer=result.answer,
                critic_score=result.critic_score,
                critic_reasoning=result.critic_reasoning,
            )
        )

    best = max(
        variants,
        key=lambda variant: variant.critic_score
        if variant.critic_score is not None
        else -1.0,
    )
    return AskEnsembleResponse(
        question=request.question,
        best_answer=best.answer,
        best_model=best.model,
        best_critic_score=best.critic_score or 0.0,
        variants=variants,
    )

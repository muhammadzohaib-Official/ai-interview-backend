"""Groq LLM factory and resilient structured-output invocation helper (LangChain only)."""

from typing import Any, Dict, Optional, Type, TypeVar

import groq
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from core.config import get_settings
from core.exceptions import (
    InterviewAppError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from core.logging import get_logger

logger = get_logger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def get_llm(
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
) -> ChatGroq:
    """Create a configured ChatGroq client honoring environment settings."""
    settings = get_settings()

    if not settings.groq_api_key:
        raise LLMProviderError(
            "GROQ_API_KEY is missing. Set GROQ_API_KEY in your environment variables.",
            details={"missing_env": "GROQ_API_KEY"},
        )

    return ChatGroq(
        model=model or settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature if temperature is None else temperature,
        max_tokens=settings.llm_max_tokens if max_tokens is None else max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def _translate_llm_error(exc: Exception, operation: str) -> InterviewAppError:
    """Translate provider/network exceptions into clean domain exceptions."""
    if isinstance(exc, InterviewAppError):
        return exc

    if isinstance(exc, groq.RateLimitError):
        logger.warning("Groq rate limit hit during %s: %s", operation, exc)
        return LLMRateLimitError(
            "AI service is temporarily rate-limited. Please retry in a few seconds.",
            details={"operation": operation, "provider": "groq"},
        )

    if isinstance(exc, (groq.APITimeoutError, TimeoutError)):
        logger.warning("Groq request timed out during %s: %s", operation, exc)
        return LLMTimeoutError(
            "AI service timed out while processing the request. Please retry.",
            details={"operation": operation, "provider": "groq"},
        )

    if isinstance(exc, (groq.APIError, groq.APIConnectionError)):
        status = getattr(exc, "status_code", None)
        if status == 429:
            return LLMRateLimitError(
                "AI service is temporarily rate-limited. Please retry in a few seconds.",
                details={"operation": operation, "provider": "groq"},
            )
        logger.error("Groq API error during %s: %s", operation, exc)
        return LLMProviderError(
            "AI provider returned an upstream error. Please try again.",
            details={"operation": operation, "provider": "groq"},
        )

    # Catch generic rate-limit messages wrapped by LangChain
    msg = str(exc).lower()
    if "rate limit" in msg or "429" in msg:
        logger.warning("Rate limit detected during %s: %s", operation, exc)
        return LLMRateLimitError(
            "AI service is temporarily rate-limited. Please retry in a few seconds.",
            details={"operation": operation, "provider": "groq"},
        )
    if "timed out" in msg or "timeout" in msg:
        logger.warning("Timeout detected during %s: %s", operation, exc)
        return LLMTimeoutError(
            "AI service timed out while processing the request. Please retry.",
            details={"operation": operation, "provider": "groq"},
        )

    logger.error("Unexpected LLM failure during %s: %s", operation, exc, exc_info=True)
    return LLMProviderError(
        f"Failed to generate a valid structured AI response during {operation}.",
        details={"operation": operation},
    )


def invoke_structured(
    prompt: ChatPromptTemplate,
    schema: Type[SchemaT],
    variables: Dict[str, Any],
    *,
    operation: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    llm: Optional[Any] = None,
) -> SchemaT:
    """Invoke a LangChain prompt with Pydantic structured output and clean error handling."""
    client = llm if llm is not None else get_llm(temperature=temperature, max_tokens=max_tokens)
    structured_llm = client.with_structured_output(schema)
    chain = prompt | structured_llm

    last_error: Optional[Exception] = None
    for attempt in range(2):
        try:
            result = chain.invoke(variables)
            if isinstance(result, schema):
                return result
            if isinstance(result, dict):
                return schema.model_validate(result)
            if result is None:
                raise ValueError(f"LLM returned None for schema {schema.__name__}")
            return schema.model_validate(result)
        except (ValidationError, ValueError) as exc:
            last_error = exc
            logger.warning(
                "Structured output validation failed on attempt %d for %s: %s",
                attempt + 1,
                operation,
                exc,
            )
            if attempt == 0:
                continue
        except Exception as exc:
            raise _translate_llm_error(exc, operation) from exc

    raise _translate_llm_error(
        last_error or ValueError("Unknown structured output validation error"),
        operation,
    )

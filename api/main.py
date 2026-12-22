"""FastAPI application entrypoint for the AI Adaptive Interview Backend."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.errors import register_exception_handlers
from api.routes.health import router as health_router
from api.routes.interview import router as interview_router
from core.config import get_settings
from core.logging import get_logger, setup_logging


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = get_logger(__name__)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Independent AI-powered adaptive technical interviewing backend built with FastAPI, "
            "LangChain, and Groq. Designed to be consumed by an external React frontend."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    origins = settings.cors_origins_list
    allow_credentials = origins != ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(interview_router)

    logger.info(
        "Initialized %s v%s (env=%s, model=%s, cors=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.groq_model,
        origins,
    )
    return app


app = create_app()

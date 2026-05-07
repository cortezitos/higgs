from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .api.routes import router
from .config import Settings
from .memory.embedder import make_embedder
from .memory.extractor import Extractor
from .memory.llm import make_llm_client
from .memory.recall import Recaller
from .memory.reranker import make_reranker
from .memory.store import Store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    logger.info(
        "Starting memory service: llm=%s embedding=%s db=%s",
        settings.llm_provider,
        settings.embedding_provider,
        settings.db_path,
    )
    store = Store(settings.db_path, embedding_dim=settings.embedding_dim)
    embedder = make_embedder(settings)
    llm = make_llm_client(settings)
    reranker = make_reranker(settings)
    extractor = Extractor(store, llm, embedder)
    recaller = Recaller(store, embedder, settings, reranker=reranker)

    app.state.settings = settings
    app.state.store = store
    app.state.embedder = embedder
    app.state.llm = llm
    app.state.reranker = reranker
    app.state.extractor = extractor
    app.state.recaller = recaller

    try:
        yield
    finally:
        logger.info("Shutting down memory service")
        store.close()
        for obj in (embedder, llm, reranker):
            close = getattr(obj, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    logger.exception("error closing %r", obj)


app = FastAPI(title="memory-service", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Always return a 4xx for malformed input — never crash, never 500.
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": exc.errors()},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "internal server error"},
    )

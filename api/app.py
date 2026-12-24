import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.documents import router as documents_router
from api.routers import router
from config import load_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_settings()
    yield


app = FastAPI(
    lifespan=lifespan,
    responses={500: {"description": "Internal server error"}},
)
app.include_router(router)
app.include_router(documents_router)


@app.exception_handler(Exception)
async def server_error(request: Request, error: Exception):
    logging.getLogger(__name__).exception("Failed to process %s", request.method)
    return JSONResponse({"detail": "Internal server error."}, status_code=500)


@app.get("/", include_in_schema=False)
@app.get("/health", summary="Check API availability")
async def health():
    return {"status": "ok"}

"""Isolated preview-only service. No tickets, shared history or model calls."""
import httpx
from fastapi import FastAPI
from desk import lookup, classify
import grounded


def read(topic, authorization):
    return httpx.get("http://127.0.0.1:8010/v1/policies/" + topic,
                     headers={"Authorization": authorization}, timeout=3,
                     follow_redirects=False, trust_env=False)


def create_app(reader=read):
    app = FastAPI(title="Workspace previews", docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(grounded.routes(lambda q: classify(lookup({"question": q})), reader, scoped=True))

    @app.middleware("http")
    async def prevent_cache(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        return response

    return app


app = create_app()

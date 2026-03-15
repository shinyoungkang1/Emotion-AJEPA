from __future__ import annotations

from .domain import ApiRoute


API_ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute("GET", "/api/v1/health", "Service health", ("system",)),
    ApiRoute("GET", "/api/v1/datasets", "List dataset sources", ("datasets",)),
    ApiRoute(
        "POST",
        "/api/v1/ingestion/download-plan",
        "Generate download commands and manual steps",
        ("datasets", "ingestion"),
    ),
    ApiRoute("GET", "/api/v1/samples", "List normalized samples", ("samples",)),
    ApiRoute(
        "POST",
        "/api/v1/embeddings/jobs",
        "Create an embedding extraction job",
        ("embeddings",),
    ),
    ApiRoute(
        "GET",
        "/api/v1/experiments",
        "List registered benchmark experiments",
        ("experiments",),
    ),
    ApiRoute(
        "POST",
        "/api/v1/evaluations/runs",
        "Run an evaluation from a saved embedding set",
        ("evaluations",),
    ),
    ApiRoute(
        "GET",
        "/api/v1/ontology",
        "Return the emotion ontology graph",
        ("ontology",),
    ),
)

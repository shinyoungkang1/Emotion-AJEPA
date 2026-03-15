# Backend Structure

The backend is intentionally framework-light for now.

- `app/domain.py`
  Shared domain objects for datasets, experiments, and API routes.
- `app/registry.py`
  Verified dataset metadata plus download-plan builders.
- `app/api_contract.py`
  The initial route contract for a future FastAPI or Flask service.
- `app/ontology.py`
  Loads the ontology so evaluations and UI use the same graph.

If we turn this into a running service, FastAPI is the most natural next step.

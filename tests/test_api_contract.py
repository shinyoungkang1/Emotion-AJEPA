from backend.app.api_contract import API_ROUTES


def test_api_routes_are_unique_by_method_and_path() -> None:
    keys = {(route.method, route.path) for route in API_ROUTES}
    assert len(keys) == len(API_ROUTES)


def test_core_routes_exist() -> None:
    route_paths = {route.path for route in API_ROUTES}
    assert "/api/v1/datasets" in route_paths
    assert "/api/v1/embeddings/jobs" in route_paths
    assert "/api/v1/evaluations/runs" in route_paths
    assert "/api/v1/ontology" in route_paths

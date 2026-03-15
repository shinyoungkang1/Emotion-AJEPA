from backend.app.ontology import load_ontology


def test_ontology_property_references_resolve() -> None:
    ontology = load_ontology()
    class_ids = {item["id"] for item in ontology["classes"]}
    for prop in ontology["properties"]:
        assert prop["domain"] in class_ids
        assert prop["range"] in class_ids


def test_ontology_links_resolve() -> None:
    ontology = load_ontology()
    node_ids = {item["id"] for item in ontology["nodes"]}
    property_ids = {item["id"] for item in ontology["properties"]}
    for link in ontology["links"]:
        assert link["source"] in node_ids
        assert link["target"] in node_ids
        assert link["predicate"] in property_ids

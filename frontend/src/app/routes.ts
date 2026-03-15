export type AppRoute = {
  id: string;
  path: string;
  title: string;
  purpose: string;
};

export const appRoutes: AppRoute[] = [
  {
    id: "datasets",
    path: "/datasets",
    title: "Dataset Explorer",
    purpose: "Track source status, download blockers, and local coverage.",
  },
  {
    id: "samples",
    path: "/samples",
    title: "Sample Inspector",
    purpose: "Preview media, labels, and nearest neighbors.",
  },
  {
    id: "embeddings",
    path: "/embeddings",
    title: "Embedding Map",
    purpose: "Visualize clusters and cross-modality neighborhoods.",
  },
  {
    id: "evaluations",
    path: "/evaluations",
    title: "Evaluation Runs",
    purpose: "Inspect retrieval, classification, and clustering metrics.",
  },
  {
    id: "ontology",
    path: "/ontology",
    title: "Ontology Graph",
    purpose: "Show emotion concepts, dimensions, and dataset mappings.",
  },
];

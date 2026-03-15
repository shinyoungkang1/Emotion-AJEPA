export const apiRoutes = {
  health: "/api/v1/health",
  datasets: "/api/v1/datasets",
  downloadPlan: "/api/v1/ingestion/download-plan",
  samples: "/api/v1/samples",
  embeddingJobs: "/api/v1/embeddings/jobs",
  experiments: "/api/v1/experiments",
  evaluationRuns: "/api/v1/evaluations/runs",
  ontology: "/api/v1/ontology",
} as const;

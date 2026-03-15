export type Modality = "image" | "audio" | "video" | "text";

export type DatasetSource = {
  id: string;
  name: string;
  nativeModalities: Modality[];
  derivedModalities: Modality[];
  access: "public" | "manual" | "gated";
  license: string;
  recommendedUse: string;
  sizeHint: string;
};

export type ExperimentSpec = {
  id: string;
  name: string;
  question: string;
  datasets: string[];
  modalities: Modality[];
  metrics: string[];
  status: "planned" | "ready" | "blocked";
};

export type OntologyNode = {
  id: string;
  class: string;
  label: string;
};

export type OntologyLink = {
  source: string;
  predicate: string;
  target: string;
};

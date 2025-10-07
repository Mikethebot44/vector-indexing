export type Metric = "cosine" | "euclidean";

export type LoggerKind = "silent" | "json" | "pretty";

export type StructuredRecord = {
  id: string;
  label?: string;
  description?: string;
  metadata?: Record<string, unknown>;
  imageUrl?: string;
};

export type QueryObject = Omit<StructuredRecord, "id" | "label">;

export type ClassifyOptions = {
  topK?: number;
  threshold?: number;
  namespace?: string;
  vote?: "majority" | "weighted";
};

export type ClassifyResult = {
  predicted_label?: string;
  confidence?: number;
  top_k: Array<{
    id: string;
    similarity: number;
    metadata?: Record<string, unknown>;
    label?: string;
  }>;
};

export type IndexDataOptions = {
  batchSize?: number;
  namespace?: string;
  embedBatchSize?: number;
  concurrency?: number;
};

export type BuiltinEmbeddingProvider = "openai" | "hf";

export type EmbeddingModelConfig = {
  provider: BuiltinEmbeddingProvider;
  model: string;
  apiKey?: string;
  baseURL?: string;
  concurrency?: number;
  embedBatchSize?: number;
  inputType?: "text" | "image";
};

export type CustomEmbeddingConfig = {
  provider: "custom";
  embed: (inputs: string[]) => Promise<number[][]>;
  dimension: number;
};

export type EmbeddingConfig = EmbeddingModelConfig | CustomEmbeddingConfig;

export type PineconeConfig = {
  apiKey: string;
  indexName: string;
  metric?: Metric;
  namespace?: string;
  cloud?: "aws" | "gcp" | "azure";
  region?: string;
};

export type ClassifierConfig = {
  pinecone: PineconeConfig;
  embedding: EmbeddingConfig;
  defaults?: {
    topK?: number;
    threshold?: number;
    vote?: "majority" | "weighted";
  };
  logger?: LoggerKind | { info: (m: unknown) => void; warn: (m: unknown) => void; error: (m: unknown) => void };
  preprocess?: {
    record?: (r: StructuredRecord) => StructuredRecord;
    query?: (q: QueryObject) => QueryObject;
    text?: (s: string) => string;
  };
};

export type UpsertResult = { upsertedCount: number };


export type VectorUpsert = {
  id: string;
  values: number[];
  metadata?: Record<string, unknown>;
};

export type QueryMatch = {
  id: string;
  score: number;
  metadata?: Record<string, unknown>;
};

export interface VectorStore {
  ensureIndex(dimension: number, metric: "cosine" | "euclidean"): Promise<void>;
  upsert(vectors: VectorUpsert[], namespace?: string): Promise<{ upsertedCount: number }>;
  query(vector: number[], topK: number, namespace?: string): Promise<QueryMatch[]>;
  update(id: string, vector: number[], metadata?: Record<string, unknown>, namespace?: string): Promise<void>;
  deleteIndex(): Promise<void>;
}




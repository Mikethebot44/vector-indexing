import { Pinecone } from "@pinecone-database/pinecone";
import type { PineconeConfig } from "../types";
import { withRetry } from "../utils/retry";
import type { QueryMatch, VectorStore, VectorUpsert } from "./store";

export class PineconeVectorStore implements VectorStore {
  private readonly client: Pinecone;
  private readonly indexName: string;
  private metric: "cosine" | "euclidean";

  constructor(private readonly cfg: PineconeConfig) {
    this.client = new Pinecone({ apiKey: cfg.apiKey });
    this.indexName = cfg.indexName;
    this.metric = cfg.metric ?? "cosine";
  }

  async ensureIndex(dimension: number, metric: "cosine" | "euclidean"): Promise<void> {
    this.metric = metric;
    const existing = await this.client.listIndexes();
    const found = existing.indexes?.find((i) => i.name === this.indexName);
    if (found) return;
    const cloud = (this.cfg.cloud ?? "aws") as "aws" | "gcp";
    const region = this.cfg.region ?? "us-east-1";
    await this.client.createIndex({
      name: this.indexName,
      dimension,
      metric,
      spec: {
        serverless: {
          cloud,
          region,
        },
      },
    });
    // wait until index is ready
    // eslint-disable-next-line no-constant-condition
    while (true) {
      const d = await this.client.describeIndex(this.indexName);
      if (d.status?.ready) break;
      await new Promise((r) => setTimeout(r, 1000));
    }
  }

  async upsert(vectors: VectorUpsert[], namespace?: string): Promise<{ upsertedCount: number }> {
    const index = this.client.index(this.indexName).namespace(namespace ?? "");
    await withRetry(() => index.upsert(vectors.map((v) => ({ id: v.id, values: v.values, metadata: v.metadata }))));
    return { upsertedCount: vectors.length };
  }

  async query(vector: number[], topK: number, namespace?: string): Promise<QueryMatch[]> {
    const index = this.client.index(this.indexName).namespace(namespace ?? "");
    const res = await withRetry(() => index.query({ topK, vector, includeMetadata: true, includeValues: false }));
    return (res.matches ?? []).map((m) => ({ id: m.id!, score: m.score ?? 0, metadata: (m as any).metadata }));
  }

  async update(id: string, vector: number[], metadata?: Record<string, unknown>, namespace?: string): Promise<void> {
    const index = this.client.index(this.indexName).namespace(namespace ?? "");
    await index.upsert([{ id, values: vector, metadata }]);
  }

  async deleteIndex(): Promise<void> {
    await this.client.deleteIndex(this.indexName);
  }
}


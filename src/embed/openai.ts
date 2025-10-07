import OpenAI from "openai";
import pLimit from "p-limit";
import type { EmbeddingModelConfig } from "../types";
import { withRetry } from "../utils/retry";
import type { EmbeddingProvider } from "./provider";

const MODEL_DIMENSIONS: Record<string, number> = {
  "text-embedding-3-small": 1536,
  "text-embedding-3-large": 3072,
};

export class OpenAIEmbeddingProvider implements EmbeddingProvider {
  public readonly dimension: number;
  public readonly modality = "text" as const;
  private readonly client: OpenAI;
  private readonly model: string;
  private readonly batchSize: number;
  private readonly concurrency: number;

  constructor(cfg: EmbeddingModelConfig) {
    if (!cfg.apiKey) throw new Error("OpenAI apiKey is required");
    this.client = new OpenAI({ apiKey: cfg.apiKey, baseURL: cfg.baseURL });
    this.model = cfg.model;
    this.dimension = MODEL_DIMENSIONS[cfg.model] ?? 1536;
    this.batchSize = cfg.embedBatchSize ?? 256;
    this.concurrency = cfg.concurrency ?? 4;
  }

  async embedTextBatch(texts: string[]): Promise<number[][]> {
    if (texts.length === 0) return [];
    const chunks: string[][] = [];
    for (let i = 0; i < texts.length; i += this.batchSize) {
      chunks.push(texts.slice(i, i + this.batchSize));
    }
    const limit = pLimit(this.concurrency);
    const results = await Promise.all(
      chunks.map((chunk) =>
        limit(async () => {
          const res = await withRetry(() =>
            this.client.embeddings.create({
              model: this.model,
              input: chunk,
            }),
          );
          // OpenAI returns data in the same order
          return res.data.map((d) => d.embedding as number[]);
        }),
      ),
    );
    return results.flat();
  }
}


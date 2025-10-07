import { z } from "zod";
import type { ClassifierConfig, EmbeddingConfig, PineconeConfig } from "./types";

const embeddingSchema: z.ZodType<EmbeddingConfig> = z.union([
  z.object({
    provider: z.enum(["openai", "hf"]),
    model: z.string(),
    apiKey: z.string().optional(),
    baseURL: z.string().url().optional(),
    concurrency: z.number().int().positive().optional(),
    embedBatchSize: z.number().int().positive().optional(),
    inputType: z.enum(["text", "image"]).optional(),
  }),
  z.object({
    provider: z.literal("custom"),
    embed: z.function().args(z.array(z.string())).returns(z.promise(z.array(z.array(z.number())))),
    dimension: z.number().int().positive(),
  }),
]);

const pineconeSchema: z.ZodType<PineconeConfig> = z.object({
  apiKey: z.string().min(1),
  indexName: z.string().min(1),
  metric: z.enum(["cosine", "euclidean"]).optional(),
  namespace: z.string().optional(),
  cloud: z.enum(["aws", "gcp", "azure"]).optional(),
  region: z.string().optional(),
});

export const classifierConfigSchema = z.object({
  pinecone: pineconeSchema,
  embedding: embeddingSchema,
  defaults: z
    .object({
      topK: z.number().int().positive().optional(),
      threshold: z.number().min(0).max(1).optional(),
      vote: z.enum(["majority", "weighted"]).optional(),
    })
    .optional(),
  logger: z.any().optional(),
});

export function validateConfig(config: unknown): ClassifierConfig {
  const parsed = classifierConfigSchema.parse(config);
  return parsed as ClassifierConfig;
}


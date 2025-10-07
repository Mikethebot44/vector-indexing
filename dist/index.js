// src/config.ts
import { z } from "zod";
var embeddingSchema = z.union([
  z.object({
    provider: z.enum(["openai", "cohere", "hf"]),
    model: z.string(),
    apiKey: z.string().optional(),
    baseURL: z.string().url().optional(),
    concurrency: z.number().int().positive().optional(),
    embedBatchSize: z.number().int().positive().optional()
  }),
  z.object({
    provider: z.literal("custom"),
    embed: z.function().args(z.array(z.string())).returns(z.promise(z.array(z.array(z.number())))),
    dimension: z.number().int().positive()
  })
]);
var pineconeSchema = z.object({
  apiKey: z.string().min(1),
  indexName: z.string().min(1),
  metric: z.enum(["cosine", "euclidean"]).optional(),
  namespace: z.string().optional(),
  cloud: z.enum(["aws", "gcp", "azure"]).optional(),
  region: z.string().optional()
});
var classifierConfigSchema = z.object({
  pinecone: pineconeSchema,
  embedding: embeddingSchema,
  defaults: z.object({
    topK: z.number().int().positive().optional(),
    threshold: z.number().min(0).max(1).optional(),
    vote: z.enum(["majority", "weighted"]).optional()
  }).optional(),
  logger: z.any().optional()
});
function validateConfig(config) {
  const parsed = classifierConfigSchema.parse(config);
  return parsed;
}

// src/preprocess/text.ts
function normalizeText(input, opts = {}) {
  const { lowercase = true, trim = true, collapseWhitespace = true } = opts;
  let s = input;
  if (trim) s = s.trim();
  if (collapseWhitespace) s = s.replace(/\s+/g, " ");
  if (lowercase) s = s.toLowerCase();
  return s;
}

// src/utils/logger.ts
function createLogger(kind) {
  if (!kind || kind === "silent") {
    return { info: () => {
    }, warn: () => {
    }, error: () => {
    } };
  }
  if (typeof kind === "object") return kind;
  if (kind === "json") {
    return {
      info: (m) => process.stdout.write(JSON.stringify({ level: "info", message: m }) + "\n"),
      warn: (m) => process.stdout.write(JSON.stringify({ level: "warn", message: m }) + "\n"),
      error: (m) => process.stderr.write(JSON.stringify({ level: "error", message: m }) + "\n")
    };
  }
  return {
    info: (m) => process.stdout.write(`[vector-classifier] INFO: ${String(m)}
`),
    warn: (m) => process.stdout.write(`[vector-classifier] WARN: ${String(m)}
`),
    error: (m) => process.stderr.write(`[vector-classifier] ERROR: ${String(m)}
`)
  };
}

// src/embed/openai.ts
import OpenAI from "openai";
import pLimit from "p-limit";

// src/utils/retry.ts
async function withRetry(fn, opts = {}) {
  const retries = opts.retries ?? 3;
  const minDelay = opts.minDelayMs ?? 250;
  const maxDelay = opts.maxDelayMs ?? 4e3;
  let attempt = 0;
  while (true) {
    try {
      return await fn();
    } catch (err) {
      attempt++;
      if (attempt > retries) throw err;
      const jitter = Math.random() * minDelay;
      const delay = Math.min(maxDelay, minDelay * 2 ** (attempt - 1)) + jitter;
      await new Promise((r) => setTimeout(r, delay));
    }
  }
}

// src/embed/openai.ts
var MODEL_DIMENSIONS = {
  "text-embedding-3-small": 1536,
  "text-embedding-3-large": 3072
};
var OpenAIEmbeddingProvider = class {
  constructor(cfg) {
    if (!cfg.apiKey) throw new Error("OpenAI apiKey is required");
    this.client = new OpenAI({ apiKey: cfg.apiKey, baseURL: cfg.baseURL });
    this.model = cfg.model;
    this.dimension = MODEL_DIMENSIONS[cfg.model] ?? 1536;
    this.batchSize = cfg.embedBatchSize ?? 256;
    this.concurrency = cfg.concurrency ?? 4;
  }
  async embedBatch(texts) {
    if (texts.length === 0) return [];
    const chunks = [];
    for (let i = 0; i < texts.length; i += this.batchSize) {
      chunks.push(texts.slice(i, i + this.batchSize));
    }
    const limit = pLimit(this.concurrency);
    const results = await Promise.all(
      chunks.map(
        (chunk) => limit(async () => {
          const res = await withRetry(
            () => this.client.embeddings.create({
              model: this.model,
              input: chunk
            })
          );
          return res.data.map((d) => d.embedding);
        })
      )
    );
    return results.flat();
  }
};

// src/vector/pinecone.ts
import { Pinecone } from "@pinecone-database/pinecone";
var PineconeVectorStore = class {
  constructor(cfg) {
    this.cfg = cfg;
    this.client = new Pinecone({ apiKey: cfg.apiKey });
    this.indexName = cfg.indexName;
    this.metric = cfg.metric ?? "cosine";
  }
  async ensureIndex(dimension, metric) {
    this.metric = metric;
    const existing = await this.client.listIndexes();
    const found = existing.indexes?.find((i) => i.name === this.indexName);
    if (found) return;
    await this.client.createIndex({
      name: this.indexName,
      dimension,
      metric
    });
    while (true) {
      const d = await this.client.describeIndex(this.indexName);
      if (d.status?.ready) break;
      await new Promise((r) => setTimeout(r, 1e3));
    }
  }
  async upsert(vectors, namespace) {
    const index = this.client.index(this.indexName).namespace(namespace ?? "");
    await withRetry(() => index.upsert(vectors.map((v) => ({ id: v.id, values: v.values, metadata: v.metadata }))));
    return { upsertedCount: vectors.length };
  }
  async query(vector, topK, namespace) {
    const index = this.client.index(this.indexName).namespace(namespace ?? "");
    const res = await withRetry(() => index.query({ topK, vector, includeMetadata: true, includeValues: false }));
    return (res.matches ?? []).map((m) => ({ id: m.id, score: m.score ?? 0, metadata: m.metadata }));
  }
  async update(id, vector, metadata, namespace) {
    const index = this.client.index(this.indexName).namespace(namespace ?? "");
    await index.upsert([{ id, values: vector, metadata }]);
  }
  async deleteIndex() {
    await this.client.deleteIndex(this.indexName);
  }
};

// src/utils/vote.ts
function voteLabel(matches, mode) {
  const labelScores = /* @__PURE__ */ new Map();
  for (const m of matches) {
    const label = m.label ?? "";
    if (!label) continue;
    const inc = mode === "weighted" ? m.similarity : 1;
    labelScores.set(label, (labelScores.get(label) ?? 0) + inc);
  }
  let best = { label: void 0, score: -Infinity };
  for (const [label, score] of labelScores.entries()) {
    if (score > best.score) best = { label, score };
  }
  return best;
}

// src/classifier.ts
var VectorClassifier = class {
  constructor(config) {
    this.logger = createLogger("pretty");
    const parsed = validateConfig(config);
    const defaults = {
      topK: parsed.defaults?.topK ?? 5,
      threshold: parsed.defaults?.threshold ?? 0,
      vote: parsed.defaults?.vote ?? "weighted"
    };
    this.cfg = { ...parsed, defaults };
    this.logger = createLogger(parsed.logger);
    if (parsed.embedding.provider === "custom") {
      const customProvider = {
        dimension: parsed.embedding.dimension,
        embedBatch: parsed.embedding.embed
      };
      this.embedder = customProvider;
    } else {
      this.embedder = new OpenAIEmbeddingProvider(parsed.embedding);
    }
    this.store = new PineconeVectorStore(parsed.pinecone);
  }
  recordToText(r) {
    const parts = [];
    if (r.description) parts.push(r.description);
    if (r.label) parts.push(`label: ${r.label}`);
    if (r.metadata) parts.push(`metadata: ${JSON.stringify(r.metadata)}`);
    return normalizeText(parts.join(" | "));
  }
  queryToText(q) {
    const parts = [];
    if (q.description) parts.push(q.description);
    if (q.metadata) parts.push(`metadata: ${JSON.stringify(q.metadata)}`);
    return normalizeText(parts.join(" | "));
  }
  async indexData(records, options = {}) {
    const batchSize = options.batchSize ?? 256;
    const namespace = options.namespace ?? this.cfg.pinecone.namespace;
    await this.store.ensureIndex(this.embedder.dimension, this.cfg.pinecone.metric ?? "cosine");
    const texts = records.map((r) => this.recordToText(r));
    const vectors = await this.embedder.embedBatch(texts);
    const toUpsert = records.map((r, i) => ({
      id: r.id,
      values: vectors[i],
      metadata: { ...r.metadata, label: r.label, description: r.description }
    }));
    let upserted = 0;
    for (let i = 0; i < toUpsert.length; i += batchSize) {
      const batch = toUpsert.slice(i, i + batchSize);
      const res = await this.store.upsert(batch, namespace);
      upserted += res.upsertedCount;
    }
    return { upsertedCount: upserted };
  }
  async classify(query, options = {}) {
    const topK = options.topK ?? this.cfg.defaults.topK;
    const threshold = options.threshold ?? this.cfg.defaults.threshold;
    const namespace = options.namespace ?? this.cfg.pinecone.namespace;
    const vote = options.vote ?? this.cfg.defaults.vote;
    await this.store.ensureIndex(this.embedder.dimension, this.cfg.pinecone.metric ?? "cosine");
    const vector = (await this.embedder.embedBatch([this.queryToText(query)]))[0];
    const matches = await this.store.query(vector, topK, namespace);
    const filtered = matches.filter((m) => (m.score ?? 0) >= threshold);
    const top_k = filtered.map((m) => ({ id: m.id, similarity: m.score, metadata: m.metadata, label: m.metadata?.label }));
    const voted = voteLabel(top_k.map((m) => ({ label: m.label, similarity: m.similarity })), vote);
    const confidence = top_k[0]?.similarity;
    return { predicted_label: voted.label, confidence, top_k };
  }
  async batchClassify(queries, options = {}) {
    const results = [];
    for (const q of queries) {
      results.push(await this.classify(q, options));
    }
    return results;
  }
  async updateEntry(id, data, namespace) {
    const text = this.recordToText({ id, ...data });
    const [vec] = await this.embedder.embedBatch([text]);
    await this.store.update(id, vec, { ...data.metadata, label: data.label, description: data.description }, namespace ?? this.cfg.pinecone.namespace);
  }
  async deleteIndex() {
    await this.store.deleteIndex();
  }
};
export {
  VectorClassifier
};

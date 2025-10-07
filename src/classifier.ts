import { validateConfig } from "./config";
import { normalizeText } from "./preprocess/text";
import type {
  ClassifierConfig,
  ClassifyOptions,
  ClassifyResult,
  IndexDataOptions,
  QueryObject,
  StructuredRecord,
} from "./types";
import { createLogger } from "./utils/logger";
import type { EmbeddingProvider } from "./embed/provider";
import { OpenAIEmbeddingProvider } from "./embed/openai";
import { HFEmbeddingProvider } from "./embed/hf";
import { PineconeVectorStore } from "./vector/pinecone";
import type { VectorStore } from "./vector/store";
import { voteLabel } from "./utils/vote";

type InternalConfig = Required<ClassifierConfig> & { defaults: Required<NonNullable<ClassifierConfig["defaults"]>> };

export class VectorClassifier {
  private readonly cfg: InternalConfig;
  private readonly logger = createLogger("pretty");
  private readonly embedder: EmbeddingProvider;
  private readonly store: VectorStore;

  constructor(config: ClassifierConfig) {
    const parsed = validateConfig(config);
    const defaults = {
      topK: parsed.defaults?.topK ?? 5,
      threshold: parsed.defaults?.threshold ?? 0,
      vote: parsed.defaults?.vote ?? "weighted",
    } as Required<NonNullable<ClassifierConfig["defaults"]>>;
    this.cfg = { ...parsed, defaults } as InternalConfig;
    this.logger = createLogger(parsed.logger);

    if (parsed.embedding.provider === "custom") {
      const customProvider: EmbeddingProvider = {
        dimension: parsed.embedding.dimension,
        modality: "text",
        embedTextBatch: parsed.embedding.embed,
      };
      this.embedder = customProvider;
    } else if (parsed.embedding.provider === "openai") {
      this.embedder = new OpenAIEmbeddingProvider(parsed.embedding);
    } else {
      this.embedder = new HFEmbeddingProvider(parsed.embedding);
    }
    this.store = new PineconeVectorStore(parsed.pinecone);
  }

  private recordToText(r: StructuredRecord): string {
    const parts: string[] = [];
    if (r.description) parts.push(r.description);
    if (r.label) parts.push(`label: ${r.label}`);
    if (r.metadata) parts.push(`metadata: ${JSON.stringify(r.metadata)}`);
    return normalizeText(parts.join(" | "));
  }

  private queryToText(q: QueryObject): string {
    const parts: string[] = [];
    if (q.description) parts.push(q.description);
    if (q.metadata) parts.push(`metadata: ${JSON.stringify(q.metadata)}`);
    return normalizeText(parts.join(" | "));
  }

  async indexData(records: StructuredRecord[], options: IndexDataOptions = {}): Promise<{ upsertedCount: number }> {
    const batchSize = options.batchSize ?? 256;
    const namespace = options.namespace ?? this.cfg.pinecone.namespace;
    await this.store.ensureIndex(this.embedder.dimension, this.cfg.pinecone.metric ?? "cosine");

    const recs = this.cfg.preprocess?.record ? records.map((r) => this.cfg.preprocess!.record!(r)) : records;
    const texts = recs.map((r) => this.recordToText(r));
    const tproc = this.cfg.preprocess?.text;
    const processedTexts = tproc ? texts.map((t) => tproc(t)) : texts;

    let vectors: number[][] = [];
    if (this.embedder.modality === "text" && this.embedder.embedTextBatch) {
      vectors = await this.embedder.embedTextBatch(processedTexts);
    } else if (this.embedder.modality === "image" && this.embedder.embedImageBatch) {
      const urls = recs.map((r) => r.imageUrl ?? "");
      vectors = await this.embedder.embedImageBatch(urls);
    } else {
      throw new Error("Embedding provider does not support required modality");
    }

    const toUpsert = recs.map((r, i) => ({
      id: r.id,
      values: vectors[i],
      metadata: { ...r.metadata, label: r.label, description: r.description },
    }));

    let upserted = 0;
    for (let i = 0; i < toUpsert.length; i += batchSize) {
      const batch = toUpsert.slice(i, i + batchSize);
      const res = await this.store.upsert(batch, namespace);
      upserted += res.upsertedCount;
    }
    return { upsertedCount: upserted };
  }

  async classify(query: QueryObject, options: ClassifyOptions = {}): Promise<ClassifyResult> {
    const topK = options.topK ?? this.cfg.defaults.topK;
    const threshold = options.threshold ?? this.cfg.defaults.threshold;
    const namespace = options.namespace ?? this.cfg.pinecone.namespace;
    const vote = options.vote ?? this.cfg.defaults.vote;

    await this.store.ensureIndex(this.embedder.dimension, this.cfg.pinecone.metric ?? "cosine");
    const q = this.cfg.preprocess?.query ? this.cfg.preprocess.query(query) : query;
    const qtext = this.cfg.preprocess?.text ? this.cfg.preprocess.text(this.queryToText(q)) : this.queryToText(q);
    let vector: number[];
    if (this.embedder.modality === "text" && this.embedder.embedTextBatch) {
      vector = (await this.embedder.embedTextBatch([qtext]))[0];
    } else if (this.embedder.modality === "image" && this.embedder.embedImageBatch) {
      const url = q.imageUrl ?? "";
      vector = (await this.embedder.embedImageBatch([url]))[0];
    } else {
      throw new Error("Embedding provider does not support required modality");
    }

    const matches = await this.store.query(vector, topK, namespace);

    const toSimilarity = (score: number): number => {
      if ((this.cfg.pinecone.metric ?? "cosine") === "euclidean") return 1 / (1 + Math.max(0, score));
      return score;
    };

    const withSim = matches.map((m) => ({ id: m.id, similarity: toSimilarity(m.score ?? 0), metadata: m.metadata, label: (m.metadata as any)?.label }));
    const top_k = withSim.filter((m) => m.similarity >= threshold);
    const voted = voteLabel(top_k.map((m) => ({ label: m.label, similarity: m.similarity })), vote);
    const confidence = top_k[0]?.similarity;
    return { predicted_label: voted.label, confidence, top_k };
  }

  async batchClassify(queries: QueryObject[], options: ClassifyOptions = {}): Promise<ClassifyResult[]> {
    const results: ClassifyResult[] = [];
    for (const q of queries) results.push(await this.classify(q, options));
    return results;
  }

  async updateEntry(id: string, data: Omit<StructuredRecord, "id"> & { id?: string }, namespace?: string): Promise<void> {
    const rr = this.cfg.preprocess?.record ? this.cfg.preprocess.record({ id, ...data }) : { id, ...data };
    const text = this.recordToText(rr);
    let vec: number[];
    if (this.embedder.modality === "text" && this.embedder.embedTextBatch) vec = (await this.embedder.embedTextBatch([text]))[0];
    else if (this.embedder.modality === "image" && this.embedder.embedImageBatch) vec = (await this.embedder.embedImageBatch([rr.imageUrl ?? ""]))[0];
    else throw new Error("Embedding provider does not support required modality");
    await this.store.update(id, vec, { ...rr.metadata, label: rr.label, description: rr.description }, namespace ?? this.cfg.pinecone.namespace);
  }

  async deleteIndex(): Promise<void> {
    await this.store.deleteIndex();
  }
}


type Metric = "cosine" | "euclidean";
type LoggerKind = "silent" | "json" | "pretty";
type StructuredRecord = {
    id: string;
    label?: string;
    description?: string;
    metadata?: Record<string, unknown>;
};
type QueryObject = Omit<StructuredRecord, "id" | "label">;
type ClassifyOptions = {
    topK?: number;
    threshold?: number;
    namespace?: string;
    vote?: "majority" | "weighted";
};
type ClassifyResult = {
    predicted_label?: string;
    confidence?: number;
    top_k: Array<{
        id: string;
        similarity: number;
        metadata?: Record<string, unknown>;
        label?: string;
    }>;
};
type IndexDataOptions = {
    batchSize?: number;
    namespace?: string;
    embedBatchSize?: number;
    concurrency?: number;
};
type BuiltinEmbeddingProvider = "openai" | "cohere" | "hf";
type EmbeddingModelConfig = {
    provider: BuiltinEmbeddingProvider;
    model: string;
    apiKey?: string;
    baseURL?: string;
    concurrency?: number;
    embedBatchSize?: number;
};
type CustomEmbeddingConfig = {
    provider: "custom";
    embed: (texts: string[]) => Promise<number[][]>;
    dimension: number;
};
type EmbeddingConfig = EmbeddingModelConfig | CustomEmbeddingConfig;
type PineconeConfig = {
    apiKey: string;
    indexName: string;
    metric?: Metric;
    namespace?: string;
    cloud?: "aws" | "gcp" | "azure";
    region?: string;
};
type ClassifierConfig = {
    pinecone: PineconeConfig;
    embedding: EmbeddingConfig;
    defaults?: {
        topK?: number;
        threshold?: number;
        vote?: "majority" | "weighted";
    };
    logger?: LoggerKind | {
        info: (m: unknown) => void;
        warn: (m: unknown) => void;
        error: (m: unknown) => void;
    };
};

declare class VectorClassifier {
    private readonly cfg;
    private readonly logger;
    private readonly embedder;
    private readonly store;
    constructor(config: ClassifierConfig);
    private recordToText;
    private queryToText;
    indexData(records: StructuredRecord[], options?: IndexDataOptions): Promise<{
        upsertedCount: number;
    }>;
    classify(query: QueryObject, options?: ClassifyOptions): Promise<ClassifyResult>;
    batchClassify(queries: QueryObject[], options?: ClassifyOptions): Promise<ClassifyResult[]>;
    updateEntry(id: string, data: Omit<StructuredRecord, "id"> & {
        id?: string;
    }, namespace?: string): Promise<void>;
    deleteIndex(): Promise<void>;
}

export { type ClassifyOptions, type ClassifyResult, type QueryObject, type StructuredRecord, VectorClassifier };

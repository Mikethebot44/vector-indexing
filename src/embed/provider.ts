export interface EmbeddingProvider {
  readonly dimension: number;
  readonly modality: "text" | "image";
  embedTextBatch?(texts: string[]): Promise<number[][]>;
  embedImageBatch?(imageUrls: string[]): Promise<number[][]>;
}



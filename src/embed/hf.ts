import type { EmbeddingModelConfig } from "../types";
import type { EmbeddingProvider } from "./provider";
import { HfInference } from "@huggingface/inference";
import pLimit from "p-limit";

// Minimal mapping; allow override via config if needed
const DEFAULT_DIMENSIONS: Record<string, number> = {
  "sentence-transformers/all-MiniLM-L6-v2": 384,
  "sentence-transformers/all-mpnet-base-v2": 768,
  "sentence-transformers/clip-ViT-B-32": 512,
  "openai/clip-vit-base-patch32": 512,
  "laion/CLIP-ViT-B-32-laion2B-s34B-b79K": 512,
  // google/vit-base-patch16-224 is an image classification model (ImageNet-1k)
  // We'll treat logits as a 1000-dim embedding when using classification fallback
  "google/vit-base-patch16-224": 1000,
};

function inferContentType(url: string): string {
  const u = url.toLowerCase();
  if (u.endsWith(".png")) return "image/png";
  if (u.endsWith(".gif")) return "image/gif";
  if (u.endsWith(".webp")) return "image/webp";
  if (u.endsWith(".bmp")) return "image/bmp";
  if (u.endsWith(".tif") || u.endsWith(".tiff")) return "image/tiff";
  return "image/jpeg";
}

export class HFEmbeddingProvider implements EmbeddingProvider {
  public readonly dimension: number;
  public readonly modality: "text" | "image";
  private readonly client: HfInference;
  private readonly model: string;
  private readonly batchSize: number;
  private readonly concurrency: number;
  private readonly provider: string;
  private readonly endpointUrl?: string;
  private readonly token: string;
  private readonly direct: boolean;

  constructor(cfg: EmbeddingModelConfig) {
    if (!cfg.apiKey) throw new Error("Hugging Face apiKey is required");
    this.client = new HfInference(cfg.apiKey);
    this.token = cfg.apiKey;
    this.model = cfg.model;
    this.modality = cfg.inputType ?? "text";
    this.dimension = DEFAULT_DIMENSIONS[cfg.model] ?? 512;
    this.batchSize = cfg.embedBatchSize ?? 64;
    this.concurrency = cfg.concurrency ?? 2;
    this.provider = process.env.VC_HF_PROVIDER ?? "hf-inference"; // force official Inference API by default
    this.endpointUrl = process.env.VC_HF_ENDPOINT_URL; // optional direct endpoint override
    this.direct = String(process.env.VC_HF_DIRECT ?? "false").toLowerCase() === "true";
  }

  async embedTextBatch(texts: string[]): Promise<number[][]> {
    if (this.modality !== "text") throw new Error("HF provider configured for image; cannot embed text");
    const chunks: string[][] = [];
    for (let i = 0; i < texts.length; i += this.batchSize) chunks.push(texts.slice(i, i + this.batchSize));
    const limit = pLimit(this.concurrency);
    const results = await Promise.all(
      chunks.map((chunk) =>
        limit(async () => {
          if (this.endpointUrl) {
            const res = await fetch(this.endpointUrl, {
              method: "POST",
              headers: {
                Authorization: `Bearer ${this.token}`,
                "Content-Type": "application/json",
              },
              body: JSON.stringify({ inputs: chunk }),
            });
            if (!res.ok) throw new Error(`HF endpoint error: ${res.status}`);
            const data = (await res.json()) as number[][];
            return data;
          }
          if (this.direct) {
            const api = `https://api-inference.huggingface.co/models/${this.model}`;
            const res = await fetch(api, {
              method: "POST",
              headers: {
                Authorization: `Bearer ${this.token}`,
                "Content-Type": "application/json",
              },
              body: JSON.stringify({ inputs: chunk }),
            });
            if (!res.ok) throw new Error(`HF direct error: ${res.status}`);
            const data = (await res.json()) as number[][];
            return data;
          }
          const embeds = await this.client.featureExtraction({ model: this.model, inputs: chunk, provider: this.provider as any });
          return embeds as number[][];
        }),
      ),
    );
    return results.flat();
  }

  async embedImageBatch(imageUrls: string[]): Promise<number[][]> {
    if (this.modality !== "image") throw new Error("HF provider configured for text; cannot embed image");
    const chunks: string[][] = [];
    for (let i = 0; i < imageUrls.length; i += this.batchSize) chunks.push(imageUrls.slice(i, i + this.batchSize));
    const limit = pLimit(this.concurrency);
    const results = await Promise.all(
      chunks.map((chunk) =>
        limit(async () => {
          const outs: number[][] = [];
          for (const url of chunk) {
            const fetchBytes = async (): Promise<Uint8Array> => {
              const img = await fetch(url);
              return new Uint8Array(await img.arrayBuffer());
            };
            const ctype = inferContentType(url);

            // 1) Direct endpoint override (binary)
            if (this.endpointUrl) {
              const body = await fetchBytes();
              const res = await fetch(this.endpointUrl, {
                method: "POST",
                headers: { Authorization: `Bearer ${this.token}`, "Content-Type": "application/octet-stream" },
                body,
              });
              if (!res.ok) throw new Error(`HF endpoint error: ${res.status}`);
              const data = (await res.json()) as number[];
              outs.push(data);
              continue;
            }

            // 2) Prefer feature extraction API (send bytes)
            try {
              if (this.direct) {
                const body = await fetchBytes();
                const api = `https://api-inference.huggingface.co/models/${this.model}`;
                const res = await fetch(api, {
                  method: "POST",
                  headers: { Authorization: `Bearer ${this.token}`, "Content-Type": ctype },
                  body,
                });
                if (!res.ok) throw new Error(`HF direct error: ${res.status}`);
                const data = (await res.json()) as number[];
                outs.push(data);
              } else {
                const bytes = await fetchBytes();
                const blob = new Blob([bytes], { type: ctype });
                const res = await this.client.imageFeatureExtraction({ model: this.model, inputs: blob as any, provider: this.provider as any });
                outs.push(res as unknown as number[]);
              }
            } catch {
              // 3) Fallback: image classification (send bytes) → treat logits/top-k as embedding
              if (this.direct) {
                const body = await fetchBytes();
                const api = `https://api-inference.huggingface.co/models/${this.model}`;
                const res = await fetch(api, {
                  method: "POST",
                  headers: { Authorization: `Bearer ${this.token}`, "Content-Type": ctype },
                  body,
                });
                if (!res.ok) throw new Error(`HF direct error: ${res.status}`);
                const data = (await res.json()) as Array<{ score: number; label: string }>;
                const vec = Array.from({ length: DEFAULT_DIMENSIONS[this.model] ?? 1000 }, () => 0);
                for (const item of data) {
                  const idx = Math.abs(hashString(item.label)) % vec.length;
                  vec[idx] = item.score;
                }
                outs.push(vec);
              } else {
                const bytes = await fetchBytes();
                const blob = new Blob([bytes], { type: ctype });
                const preds = await this.client.imageClassification({ model: this.model, inputs: blob as any, provider: this.provider as any });
                const vec = Array.from({ length: DEFAULT_DIMENSIONS[this.model] ?? 1000 }, () => 0);
                for (const item of preds as Array<{ score: number; label: string }>) {
                  const idx = Math.abs(hashString(item.label)) % vec.length;
                  vec[idx] = item.score;
                }
                outs.push(vec);
              }
            }
          }
          return outs;
        }),
      ),
    );
    return results.flat();
  }
}

function hashString(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
  return h;
}


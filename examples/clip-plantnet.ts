import "dotenv/config";
import { VectorClassifier } from "../src";

type PlantRow = { id: string; label?: string; imageUrl: string };

async function fetchPlantnetSample(limit = 20): Promise<PlantRow[]> {
  const url = new URL("https://datasets-server.huggingface.co/rows");
  url.searchParams.set("dataset", "mikehemberger/plantnet300K");
  url.searchParams.set("config", "default");
  url.searchParams.set("split", "train");
  url.searchParams.set("offset", "0");
  url.searchParams.set("length", String(limit));
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch dataset rows: ${res.status}`);
  const data = (await res.json()) as any;
  const features: Array<{ name: string }> = data.features ?? [];
  const imageCol = features.find((f) => f.name === "image");
  const labelCol = features.find((f) => f.name === "label");
  const rows: any[] = data.rows ?? [];
  const out: PlantRow[] = [];
  for (const r of rows) {
    const rowObj = r.row ?? {};
    // Prefer name-based access
    const imgCell = imageCol ? rowObj[imageCol.name] : undefined;
    const labelCell = labelCol ? rowObj[labelCol.name] : undefined;
    const src: string | undefined = imgCell?.src ?? imgCell?.image?.src ?? imgCell?.url ?? imgCell?.value?.src;
    const labelVal: string | undefined = String(labelCell?.value ?? labelCell ?? "");
    if (src) out.push({ id: String(r.row_idx ?? out.length), label: labelVal, imageUrl: src });
  }
  return out;
}

async function main() {
  // Requires: HF_TOKEN, PINECONE_API_KEY
  if (!process.env.HF_TOKEN) throw new Error("HF_TOKEN is required for Hugging Face inference");
  if (!process.env.PINECONE_API_KEY) throw new Error("PINECONE_API_KEY is required for Pinecone");

  const sample = await fetchPlantnetSample(24);
  if (sample.length === 0) throw new Error("No sample rows found from plantnet300K");

  const classifier = new VectorClassifier({
    pinecone: {
      apiKey: process.env.PINECONE_API_KEY!,
      indexName: process.env.VC_INDEX ?? "plantnet-clip",
      metric: "cosine",
      namespace: process.env.VC_NAMESPACE ?? "dev",
      cloud: (process.env.VC_CLOUD as any) ?? "aws",
      region: process.env.VC_REGION ?? "us-east-1",
    },
    embedding: {
      provider: "hf",
      model: process.env.VC_MODEL ?? "sentence-transformers/clip-ViT-B-32",
      apiKey: process.env.HF_TOKEN,
      inputType: "image",
      embedBatchSize: 8,
      concurrency: 2,
    },
    preprocess: {
      record: (r) => r, // passthrough; could resize/normalize URLs here if needed
      query: (q) => q,
    },
  });

  // Index a small batch from the dataset
  await classifier.indexData(
    sample.map((r) => ({ id: r.id, label: r.label, imageUrl: r.imageUrl, metadata: { dataset: "plantnet300K" } })),
    { batchSize: 16 },
  );

  // Give Pinecone a brief moment to index vectors
  await new Promise((r) => setTimeout(r, 2000));

  // Classify using one image from the sample (simulates retrieval/classification)
  const test = sample[Math.floor(Math.random() * sample.length)];
  const result = await classifier.classify({ imageUrl: test.imageUrl }, { topK: 10, threshold: 0 });
  // eslint-disable-next-line no-console
  console.log({ query_label: test.label, predicted_label: result.predicted_label, top_k: result.top_k.slice(0, 3) });
}

// eslint-disable-next-line unicorn/prefer-top-level-await
main().catch((err) => {
  // eslint-disable-next-line no-console
  console.error(err);
  process.exit(1);
});

// Reference: PlantNet-300K dataset card on Hugging Face
// https://huggingface.co/datasets/mikehemberger/plantnet300K?utm_source=chatgpt.com


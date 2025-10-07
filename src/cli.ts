#!/usr/bin/env node
import "dotenv/config";
import { Command } from "commander";
import { VectorClassifier } from "./index";

const program = new Command();
program.name("vc").description("Vector Classifier CLI").version("0.1.0");

program
  .command("index")
  .description("Index JSONL or JSON array of records")
  .requiredOption("-f, --file <path>", "Input file (JSON or JSONL)")
  .option("-n, --namespace <ns>", "Pinecone namespace")
  .action(async (opts) => {
    const fs = await import("node:fs/promises");
    const path = await import("node:path");
    const content = await fs.readFile(path.resolve(opts.file), "utf8");
    let records;
    if (content.trim().includes("\n")) {
      records = content
        .split(/\r?\n/) // JSONL
        .filter(Boolean)
        .map((l) => JSON.parse(l));
    } else {
      records = JSON.parse(content);
    }
    const classifier = createFromEnv();
    const res = await classifier.indexData(records, { namespace: opts.namespace });
    // eslint-disable-next-line no-console
    console.log({ upserted: res.upsertedCount });
  });

program
  .command("classify")
  .description("Classify a JSON query object")
  .requiredOption("-q, --query <json>", "Query JSON")
  .option("-k, --topK <num>", "Top K", (v) => Number(v), 5)
  .option("-t, --threshold <num>", "Similarity threshold", (v) => Number(v), 0)
  .option("-n, --namespace <ns>", "Pinecone namespace")
  .action(async (opts) => {
    const q = JSON.parse(opts.query);
    const classifier = createFromEnv();
    const res = await classifier.classify(q, { topK: opts.topK, threshold: opts.threshold, namespace: opts.namespace });
    // eslint-disable-next-line no-console
    console.log(res);
  });

program.parseAsync();

function createFromEnv(): VectorClassifier {
  const provider = (process.env.VC_PROVIDER ?? "openai") as "openai" | "hf" | "custom";
  const model = process.env.VC_MODEL ?? "text-embedding-3-small";
  const pinecone = {
    apiKey: process.env.PINECONE_API_KEY!,
    indexName: process.env.VC_INDEX ?? "vc-index",
    metric: (process.env.VC_METRIC as any) ?? "cosine",
    namespace: process.env.VC_NAMESPACE,
    cloud: (process.env.VC_CLOUD as any) ?? "aws",
    region: process.env.VC_REGION ?? "us-east-1",
  };
  const embedding: any = {
    provider,
    model,
    apiKey: process.env.OPENAI_API_KEY ?? process.env.HF_TOKEN,
    inputType: (process.env.VC_INPUT_TYPE as any) ?? "text",
  };
  return new VectorClassifier({ pinecone, embedding });
}



import "dotenv/config";
import { VectorClassifier } from "../src";

async function main() {
  const classifier = new VectorClassifier({
    pinecone: {
      apiKey: process.env.PINECONE_API_KEY!,
      indexName: "animals",
      metric: "cosine",
      namespace: "dev",
    },
    embedding: {
      provider: "openai",
      model: "text-embedding-3-small",
      apiKey: process.env.OPENAI_API_KEY!,
    },
  });

  await classifier.indexData([
    { id: "1", label: "Cat", description: "Small domestic cat", metadata: { color: "gray" } },
    { id: "2", label: "Dog", description: "Friendly domestic dog", metadata: { size: "medium" } },
    { id: "3", label: "Rabbit", description: "Small herbivorous mammal", metadata: { color: "white" } },
    { id: "4", label: "Parrot", description: "Colorful talking bird", metadata: { color: "green" } },
    { id: "5", label: "Goldfish", description: "Small freshwater fish", metadata: { habitat: "aquarium" } },
    { id: "6", label: "Hamster", description: "Tiny rodent pet", metadata: { color: "brown" } },
    { id: "7", label: "Horse", description: "Large domesticated animal", metadata: { size: "large" } },
    { id: "8", label: "Turtle", description: "Slow-moving reptile", metadata: { shell: "hard" } },
    { id: "9", label: "Ferret", description: "Playful carnivorous mammal", metadata: { color: "black" } },
    { id: "10", label: "Guinea Pig", description: "Small social rodent", metadata: { color: "tricolor" } },
    { id: "11", label: "Canary", description: "Small singing bird", metadata: { color: "yellow" } },
    { id: "12", label: "Lizard", description: "Scaly reptile pet", metadata: { habitat: "terrarium" } },
  ]);

  const result = await classifier.classify({ description: "Playful ferret" }, { topK: 3, threshold: 0.2 });
  // eslint-disable-next-line no-console
  console.log(result);
}

// eslint-disable-next-line unicorn/prefer-top-level-await
main().catch((err) => {
  // eslint-disable-next-line no-console
  console.error(err);
  process.exit(1);
});


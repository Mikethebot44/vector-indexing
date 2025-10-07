# VectorClassifier.js

Retrieval-based classification for structured data using embeddings and Pinecone. Zero-training, fast to integrate.

## Quickstart

1) Install

```bash
pnpm add vector-classifier @pinecone-database/pinecone openai zod p-limit
```

2) Use

```ts
import { VectorClassifier } from "vector-classifier";

const classifier = new VectorClassifier({
	pinecone: {
		apiKey: process.env.PINECONE_API_KEY!,
		indexName: "animals",
		metric: "cosine",
		namespace: "prod"
	},
	embedding: {
		provider: "openai",
		model: "text-embedding-3-small",
		apiKey: process.env.OPENAI_API_KEY!
	}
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

const result = await classifier.classify({ description: "Playful feline" }, { topK: 3, threshold: 0.2 });
console.log(result);
```

## API
- `indexData(records, options?)`
- `classify(query, options?)`
- `batchClassify(queries, options?)`
- `updateEntry(id, data)`
- `deleteIndex()`

See inline TS docs for details.

# vector-indexing

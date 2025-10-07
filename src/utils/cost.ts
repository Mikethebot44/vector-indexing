type Provider = "openai" | "hf" | "cohere" | "custom";

const OPENAI_EMBED_COST_PER_1K_TOKENS: Record<string, number> = {
  "text-embedding-3-small": 0.02 / 1000, // $0.02 / 1M tokens => 0.00002 per 1k? Adjusted example rates
  "text-embedding-3-large": 0.13 / 1000,
};

function approxTokens(text: string): number {
  // Rough: 4 chars per token
  return Math.ceil((text?.length ?? 0) / 4);
}

export function estimateEmbeddingCost(params: {
  provider: Provider;
  model: string;
  inputs: string[];
}): { tokens: number; costUSD?: number } {
  const tokens = params.inputs.reduce((acc, t) => acc + approxTokens(t), 0);
  if (params.provider === "openai") {
    const rate = OPENAI_EMBED_COST_PER_1K_TOKENS[params.model];
    if (rate) return { tokens, costUSD: (tokens / 1000) * rate };
    return { tokens };
  }
  // Unknown provider/model: return tokens only
  return { tokens };
}



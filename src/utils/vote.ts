export type LabeledMatch = { label?: string; similarity: number };

export type VoteMode = "majority" | "weighted";

export function voteLabel(matches: LabeledMatch[], mode: VoteMode): { label?: string; score: number } {
  const labelScores = new Map<string, number>();
  for (const m of matches) {
    const label = m.label ?? "";
    if (!label) continue;
    const inc = mode === "weighted" ? m.similarity : 1;
    labelScores.set(label, (labelScores.get(label) ?? 0) + inc);
  }
  let best: { label?: string; score: number } = { label: undefined, score: -Infinity };
  for (const [label, score] of labelScores.entries()) {
    if (score > best.score) best = { label, score };
  }
  return best;
}




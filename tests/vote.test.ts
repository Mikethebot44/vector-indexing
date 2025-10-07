import { describe, expect, it } from "vitest";
import { voteLabel } from "../src/utils/vote";

describe("voteLabel", () => {
  it("picks majority label", () => {
    const res = voteLabel([
      { label: "Cat", similarity: 0.9 },
      { label: "Dog", similarity: 0.8 },
      { label: "Cat", similarity: 0.7 },
    ], "majority");
    expect(res.label).toBe("Cat");
  });

  it("picks weighted max label", () => {
    const res = voteLabel([
      { label: "Cat", similarity: 0.4 },
      { label: "Dog", similarity: 0.8 },
      { label: "Cat", similarity: 0.3 },
    ], "weighted");
    expect(res.label).toBe("Dog");
  });
});




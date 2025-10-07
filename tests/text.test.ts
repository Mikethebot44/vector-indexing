import { describe, expect, it } from "vitest";
import { normalizeText } from "../src/preprocess/text";

describe("normalizeText", () => {
  it("trims, collapses whitespace, and lowercases by default", () => {
    expect(normalizeText("  Hello\nWorld \t ")).toBe("hello world");
  });
});




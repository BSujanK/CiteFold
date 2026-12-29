import { expect, test } from "vitest";
import { focusQuote } from "./focusQuote";

test("returns only the sentence that explains the requested mechanism", () => {
  const sentence = "A memory hierarchy lets the processor manage its own memory.";
  expect(focusQuote("Figure 1. " + sentence + " We report results below.", "How does the processor manage memory?")).toBe(sentence);
});

test("preserves verbatim matches and bounds long PDF text without punctuation", () => {
  const source = "Overview. " + "other words ".repeat(80) + "a particular finding " + "more words ".repeat(80);
  const quote = focusQuote(source, 'Find "a particular finding"');
  expect(quote).toContain("a particular finding");
  expect(source).toContain(quote);
  expect(quote.length).toBeLessThanOrEqual(300);
});

test("uses the cited claim to disambiguate two sentences", () => {
  expect(focusQuote("Memory supports planning. Memory supports retrieval.", "Memory?", "The system supports retrieval.")).toBe("Memory supports retrieval.");
});

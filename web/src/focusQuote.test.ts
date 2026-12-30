import { expect, test } from "vitest";
import { focusQuote, focusResult } from "./focusQuote";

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

test("keeps surrounding evidence on first display and replay without changing the PDF target", () => {
  const focus = "The method improved accuracy.";
  const quote = focus + " The effect was limited to small samples.";
  const result = {
    question: "What improved?",
    answer: { text: "Accuracy [1].", citations: [{ n: 1, focus, quote, verified: true }] },
  } as import("./api").Result;
  const shown = focusResult(result);
  expect(shown.answer.citations[0]).toMatchObject({ quote: focus, context: quote });
  expect(focusResult(shown)).toEqual(shown);
});

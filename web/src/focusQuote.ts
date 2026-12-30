import type { Citation, Result } from "./api";

const skip = new Set("the and for from with into that this which what why where when who how does did can could are have has was were their its own about paper papers use using explain describe".split(" "));
function terms(text: string) {
  return (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [])
    .filter(t => !skip.has(t) && (t.length > 2 || /^\d+$/.test(t)))
    .map(t => t.replace(/([a-z]{3,})s$/, "$1"));
}

// Always return a contiguous substring so PDF search can locate the same words.
export function focusQuote(source: string, question: string, claim = "", title = "") {
  const exact = question.match(/["“]([^"”]+)["”]/)?.[1];
  const titleTerms = new Set(terms(title));
  const query = new Set(terms(question));
  const answer = new Set(terms(claim));
  const weight = (t: string) => (query.has(t) ? (titleTerms.has(t) ? 1 : 5) : 0) + (answer.has(t) ? 3 : 0);
  let best = "", high = -Infinity;
  for (const raw of source.split(/(?<=[.!?])\s+(?=[“"(\p{Lu}\d])/u)) {
    const sentence = raw.trim().replace(/^(?:\d+(?:\.\d+)*\s+(?:[A-Z][\w-]*\s+){1,6}){1,3}(?=(?:We |An |The |Our |In this ))/, "");
    if (!sentence) continue;
    const words = [...sentence.matchAll(/\S+/g)];
    let start = 0;
    for (let end = 0; end < words.length; end++) {
      const last = words[end]!;
      const right = last.index! + last[0].length;
      while (start < end && right - words[start]!.index! > 300) start++;
      if (end + 1 < words.length && words[end + 1]!.index! + words[end + 1]![0].length - words[start]!.index! <= 300) continue;
      const line = sentence.slice(words[start]!.index!, right);
      const tokens = new Set(terms(line));
      let score = 0;
      for (const t of tokens) score += weight(t);
      if (exact && line.toLowerCase().includes(exact.toLowerCase())) score += 100;
      if (/\b(?:two|both)\b/i.test(question) && /\band\b/i.test(line)) score += 2;
      if (/[.!?]$/.test(line)) score += 1;
      if (line.length < 25 || /https?:\/\/|arXiv preprint/.test(line)) score -= 3;
      if (start || end + 1 < words.length) score -= 1;
      if (score > high) { best = line; high = score; }
    }
  }
  return best || source;
}

export function focusResult(result: Result) {
  const { answer, question } = result;
  const claims = answer.text.split(/(?<=[.!?])\s+(?!\[)|\n/);
  const focus = (c: Citation) => {
    if (!c.verified) return c;
    if (c.context && c.context.includes(c.quote)) return c;
    const claim = claims.filter(s => s.includes("[" + c.n + "]")).join(" ").replace(/\[\d+\]/g, "");
    const quote = c.focus && c.quote.includes(c.focus)
      ? c.focus
      : focusQuote(c.quote, question, claim, c.title);
    if (!quote || quote === c.quote || !c.quote.includes(quote)) return c;
    return { ...c, quote, context: c.quote };
  };
  return { ...result, answer: { ...answer, citations: answer.citations.map(focus), additional: answer.additional?.map(focus) } };
}

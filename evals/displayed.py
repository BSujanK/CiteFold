from pathlib import Path
from statistics import mean
from time import perf_counter

from rpa.answer import quote_in
from rpa.config import Settings
from rpa.evaluation import questions
from rpa.evaluation.retrieval import load
from rpa.service import Assistant


def main():
    assistant = Assistant(Settings(local_only=True))
    queries = load(Path("evals/retrieval_dev.yaml"))
    lengths = []
    ranks = []
    start = perf_counter()
    try:
        for q in queries:
            citations = assistant.ask(q.query).answer.citations
            lengths.extend(len(c.quote.split()) for c in citations)
            rank = next(
                (
                    i
                    for i, c in enumerate(citations, 1)
                    if c.verified and c.paper_id == q.paper and quote_in(q.text, c.quote)
                ),
                0,
            )
            ranks.append(rank)
            print(q.kind, rank, q.query, flush=True)
        elapsed = perf_counter() - start
        frozen = questions.load(Path("evals/questions.yaml"))
        for kind in ("single_fact", "comparison"):
            cases = [case for case in frozen if case.type == kind]
            covered = complete = exact = total = contextual = expanded = 0
            for case in cases:
                shown = [c for c in assistant.ask(case.question).answer.citations if c.verified]
                covered += case.papers.issubset({c.paper_id for c in shown})
                matches = [
                    any(c.paper_id == e.paper and quote_in(e.quote, c.quote) for c in shown) for e in case.evidence
                ]
                contexts = [
                    any(c.paper_id == e.paper and quote_in(e.quote, c.context or c.quote) for c in shown)
                    for e in case.evidence
                ]
                contextual += sum(contexts)
                expanded += all(contexts)
                complete += all(matches)
                exact += sum(matches)
                total += len(matches)
            print(kind, "context", contextual, "of", total, "complete", expanded, "of", len(cases))
            print(kind, "individual reference quotes", exact, "of", total)
            print(kind, "all sources", covered, "all exact quotes", complete, "of", len(cases))
    finally:
        assistant.box.index.client.close()
    print("Verified hits", sum(map(bool, ranks)), "/", len(ranks))
    print("MRR", mean(1 / r if r else 0 for r in ranks), "words", mean(lengths) if lengths else 0)
    print("Seconds/query", elapsed / len(ranks))


if __name__ == "__main__":
    main()

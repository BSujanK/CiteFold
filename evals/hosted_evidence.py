"""Run against the staged hosted reader, using only local search and the full retrieval budget."""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from rpa.answer import quote_in
from rpa.evaluation.questions import load


def main() -> None:
    base = Path("data/citefold").resolve()
    if not (base / "api/index.py").is_file():
        raise SystemExit("Stage the hosted reader first.")
    sys.path.insert(0, str(base))
    from api.index import app

    questions = load(Path("evals/questions.yaml"))
    with TestClient(app, headers={"X-Citefold-Provider": "local"}) as client:
        for kind in ("single_fact", "comparison"):
            cases = [case for case in questions if case.type == kind]
            total = sum(len(case.evidence) for case in cases)
            results = []
            for case in cases:
                response = client.post("/v1/ask/stream", json={"question": case.question, "mode": "agent"})
                response.raise_for_status()
                result = json.loads(response.text.split("event: result\ndata: ")[1])
                results.append([c for c in result["answer"]["citations"] if c["verified"]])
            for field in ("focus", "quote"):
                complete = matched = 0
                for case, shown in zip(cases, results, strict=True):
                    hits = [
                        any(c["paper_id"] == e.paper and quote_in(e.quote, c.get(field) or "") for c in shown)
                        for e in case.evidence
                    ]
                    matched += sum(hits)
                    complete += all(hits)
                print(kind, field, "matches", matched, "/", total, "complete", complete, "/", len(cases))


if __name__ == "__main__":
    main()

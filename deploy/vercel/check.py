"""Run from the staged Vercel directory with the project's Python interpreter."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from api.index import app, bind_quotes, citations, httpx, papers
from fastapi.testclient import TestClient
from frontend import check_hosted

check_hosted(Path("public"))

client = TestClient(app)
assert not citations([(0, papers[0], 1, "An invented sentence for the staging test.")])


def check_short_context():
    from contextual import complete_focus
    from ranking import words

    lead = "The agent creates a summary."
    detail = "It stores the result on disk."
    body = lead + " " + detail
    terms = words("Where does the agent store the summary?")
    assert complete_focus(body, detail, terms, True) == body
    assert complete_focus(body, detail, terms, False) == detail
    assert complete_focus(body, None, terms, True) is None
    assert complete_focus(body + " It persists.", body, terms, True) == body
    assert complete_focus("A " + "long " * 60 + "summary. " + detail, detail, terms, True) == detail
    name = "Dr. Jones reported a threefold improvement."
    assert complete_focus(name, name[4:], terms, False) == name


check_short_context()
q = "Which embedding model did Voyager use for its skill library?"
for name in ("groq", "gemini", "local"):
    headers = {"X-Citefold-Provider": name, "X-Provider-Key": "mock-key-only"}

    def response(url, name=name, **kw):
        assert name != "local"
        assert "mock-key-only" in str(kw["headers"])
        assert "mock-key-only" not in str(kw.get("json"))
        assert ("groq.com/" if name == "groq" else "googleapis.com/") in url
        if name == "groq":
            if "json" not in kw:
                assert url.endswith("/v1/models")
                return httpx.Response(
                    200, request=httpx.Request("GET", url), json={"data": [{"id": "openai/gpt-oss-120b"}]}
                )
            assert kw["json"]["model"] == "openai/gpt-oss-120b"
        data = (
            {
                "choices": [{"message": {"content": "Answer [1]"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 10},
            }
            if name == "groq"
            else {
                "candidates": [{"content": {"parts": [{"text": "Answer [1]"}]}}],
                "usageMetadata": {"promptTokenCount": 120, "totalTokenCount": 130},
            }
        )
        return httpx.Response(200, request=httpx.Request("GET", url), json=data)

    with patch.object(httpx, "get", response), patch.object(httpx, "post", response):
        assert client.post("/v1/session/" + name, headers=headers).status_code == 200
        res = client.post("/v1/ask/stream", headers=headers, json={"question": q})
        assert "mock-key-only" not in res.text
        result = json.loads(res.text.split("event: result\ndata: ")[1])
        hit = result["answer"]["citations"][0]
        assert hit["page"] == 6
        if name != "local":
            assert result["answer"]["text"] == "Answer [1]"
        assert client.get("/v1/papers/2305.16291/pages/6", params={"quote": hit["quote"]}).json()["marks"]
        print(name, "passed")

# A provider that refuses must reach the reader as a sentence, in the shape the page expects.
refused = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"), json={})
with patch.object(httpx, "post", lambda *_, **__: refused):
    headers = {"X-Citefold-Provider": "groq", "X-Provider-Key": "mock-key-only"}
    res = client.post("/v1/ask/stream", headers=headers, json={"question": q})
    assert "rate limit" in json.loads(res.text.split("event: error\ndata: ")[1])["detail"]
    print("provider error passed")

for reply in ("Missing source", "Invalid source [999]", "Accuracy reached 999.987% [1]."):
    with patch("api.index.remote", return_value=(reply, 12, 4)) as model:
        res = client.post("/v1/ask/stream", headers=headers, json={"question": q})
        answer = json.loads(res.text.split("event: result\ndata: ")[1])["answer"]
        assert answer["status"] == "partial" and reply not in answer["text"]
        assert "Passages from the papers [1]" in answer["text"]
        assert model.call_count == 2
        assert answer["citations"][0]["page"] == 6

with patch("api.index.remote", side_effect=[("Missing", 10, 2), ("Agent Workflow Memory [1]", 20, 5)]) as model:
    res = client.post("/v1/ask/stream", headers=headers, json={"question": "AWM"})
    result = json.loads(res.text.split("event: result\ndata: ")[1])
    assert result["answer"]["text"] == "Agent Workflow Memory [1]"
    assert result["usage"]["input_tokens"] == 30 and result["usage"]["output_tokens"] == 7
    first = result["answer"]["citations"][0]
    assert "Agent Workflow Memory (AWM)" in first["quote"] and first["quote"].endswith(".")
    assert client.get("/v1/papers/{}/pages/1".format(first["paper_id"]), params={"quote": first["quote"]}).json()[
        "marks"
    ]
    assert "Try again" in model.call_args.args[2]


with patch("api.index.remote") as model, patch("api.index.discovery.search", return_value=[]):
    res = client.post("/v1/ask/stream", headers=headers, json={"question": "zznocorpusmatchzz"})
    assert json.loads(res.text.split("event: result\ndata: ")[1])["answer"]["status"] == "not_found"
    model.assert_not_called()
print("citation and empty search checks passed")

from sources.models import PaperMeta  # noqa: E402

record = PaperMeta(paper_id="2601.12345", title="Test discovery", abstract="Cues for exampletermxyz.")
with (
    patch("api.index.discovery.search", return_value=[record]) as lookup,
    patch("api.index.remote", return_value=("Evidence [1]", 1, 2)),
):
    for provider in ("local", "groq"):
        res = client.post(
            "/v1/ask/stream",
            headers={"X-Citefold-Provider": provider, "X-Provider-Key": "mock-key-only"},
            json={"question": "exampletermxyz"},
        )
        result = json.loads(res.text.split("event: result\ndata: ")[1])
        if provider == "local":
            lookup.assert_not_called()
            assert not result["answer"]["citations"]
        else:
            lookup.assert_called_once_with("exampletermxyz", 4)
            assert result["answer"]["status"] == "partial"
            assert result["answer"]["citations"][0]["page"] == 0
            assert "abstracts only" in result["answer"]["text"]
print("discovery and local isolation passed")

comparison = "Compare Voyager on skill library with findings from MemGPT on archival storage."
headers = {"X-Citefold-Provider": "groq", "X-Provider-Key": "mock-key-only"}
for reply, expected in [("Only the first [1]", "partial"), ("First [1], second [2]", "answered")]:
    with patch("api.index.remote", side_effect=[("First [1]", 1, 2), (reply, 1, 2)]) as model:
        res = client.post("/v1/ask/stream", headers=headers, json={"question": comparison})
        answer = json.loads(res.text.split("event: result\ndata: ")[1])["answer"]
        assert model.call_count == 2 and answer["status"] == expected
        assert len({h["paper_id"] for h in answer["citations"][:2]}) == 2
        assert len({h["evidence_id"] for h in answer["citations"]}) == len(answer["citations"])
print("comparison coverage passed")

# Independent evidence on the same page must survive deduplication.
from ranking import Ranker  # noqa: E402

paper = dict(paper_id="1234.56789", short="Atlas", title="Atlas Method")
source = (
    "The validation benchmark reports measured precision after fine tuning. "
    + "The article also discusses background research. " * 50
    + "Latency measurements show how quickly the network processes new input."
)
ranker = Ranker(Path.cwd(), [paper], {paper["paper_id"]: [source]})
rows = ranker.find("Explain validation precision in Atlas. What affects network latency?")
assert len(rows) >= 2 and all(row[3] in source for row in rows)
assert any("validation benchmark" in row[3] for row in rows[:2])
assert any("Latency measurements" in row[3] for row in rows[:2])
print("same page coverage passed")


# A repeated topic may identify more pages than the primary answer can show.
paper["pages"] = 3
books = [f"Measured accuracy and latency improved after training on corpus {i}." for i in range(3)]
reader = Ranker(Path.cwd(), [paper], {paper["paper_id"]: books})
topic = "In Atlas, explain correctness, latency, learning, dataset."
shown = [{"paper_id": paper["paper_id"], "page": 1, "quote": books[0]}]
assert [n for _, _, n, _ in reader.other_matches(topic, shown)] == [2, 3]
assert not reader.other_matches("In Atlas, explain latency, hardware, photosynthesis.", shown)
assert reader.find("In Atlas, what lies between Measured accuracy ... on corpus 2.?")[0][2] == 3
print("Additional evidence and omitted text checks passed")


def check_related_sources():
    works = [
        dict(paper_id="aa", short="Atlas", title="The Atlas Experiment", pages=2),
        dict(paper_id="bb", short="Beacon", title="Beacon Protocol", pages=2),
        dict(paper_id="cc", short="Chisel", title="Chisel Review", pages=2),
    ]
    books = {
        "aa": [
            "Atlas introduces a new training algorithm for classifiers.",
            "Our estimator relies on Beacon for scoring the matches.",
        ],
        "bb": [
            "Beacon was introduced to improve retrieval.",
            "The scoring rule multiplies recall by the proportion of valid results.",
        ],
        "cc": ["This unrelated work presents a review of databases.", "No experiments are reported here."],
    }
    index = Ranker(Path.cwd(), works, books)
    rows = index.find("What scoring rule does Atlas rely on, and which method is it based on?")
    assert any(m["paper_id"] == "aa" and "Beacon" in s for _, m, _, s in rows)
    assert any(m["paper_id"] == "bb" and "multiplies recall" in s for _, m, _, s in rows)
    assert all(m["paper_id"] != "cc" for _, m, _, s in rows)
    for query in ("According to Atlas only, what is the scoring rule based on?", 'Find "scoring" in Atlas'):
        rows = index.find(query)
        assert rows and all(m["paper_id"] == "aa" for _, m, _, s in rows)
    brief = Ranker(Path.cwd(), works, {k: [" ".join(v)] for k, v in books.items()})
    for q in ('Which protocol did "Atlas" use for scoring?', "Were Atlas and Beacon introduced together?"):
        assert {m["paper_id"] for _, m, _, s in brief.find(q)[:2]} == {"aa", "bb"}


check_related_sources()
print("Cross-source discovery checks passed")


# Validate the visible sentence, not merely the surrounding retrieval window.
def check_focused_evidence():
    cases = [
        ("How does Voyager look up skills it has learned before?", "skill retrieval", 1),
        ("What does Voyager store for reuse, and how does it retrieve it?", "skill library", 1),
        ("How does MemGPT deal with a conversation that no longer fits in the prompt?", "flush", 1),
        ("What keeps MemGPT from losing access to evicted messages?", "recall storage", 1),
        ("How does Reflexion avoid repeating mistakes without updating weights?", "linguistic feedback", 1),
        ("Which signals does Reflexion turn into verbal feedback?", "binary or scalar", 2),
    ]
    for question, expected, cutoff in cases:
        res = client.post("/v1/ask/stream", headers={"X-Citefold-Provider": "local"}, json={"question": question})
        hits = json.loads(res.text.split("event: result\ndata: ")[1])["answer"]["citations"]
        hit = next(c for c in hits[:cutoff] if expected in c.get("focus", "").lower())
        assert hit["focus"] in hit["quote"]
        page = client.get(f"/v1/papers/{hit['paper_id']}/pages/{hit['page']}", params={"quote": hit["focus"]})
        assert page.json()["marks"], question
    print("Contextual sentence and PDF checks passed")


if (Path("data") / "rerank.onnx").is_file():
    check_focused_evidence()

    # A low similarity score alone must not veto a useful paraphrase.
    from api.index import ranker as hosted_reader
    from contextual import select

    key = next(iter(hosted_reader.meta))
    candidates = [
        (1, hosted_reader.meta[key], page, line)
        for page, line in enumerate(
            [
                "The oldest entries are evicted when storage reaches capacity.",
                "An archival copy is retained for later lookup.",
                "The most recent entry remains visible.",
                "What occurs when the workspace fills completely? See the discussion below.",
            ],
            1,
        )
    ]
    diagnostics = {}
    with patch.object(hosted_reader.dense, "rank", return_value={None: [(key, 1, 10, 0.42)]}):
        chosen = select(
            hosted_reader,
            "What occurs when the workspace fills completely?",
            candidates[:3],
            3,
            diagnostics=diagnostics,
        )
        assert diagnostics.get("weak") and len(chosen) == 3
        chosen = select(hosted_reader, "What occurs when the workspace fills completely?", candidates, 4)
        assert {row[2] for row, _ in chosen[:3]} == {1, 2, 3}
        assert all(line in row[3] for row, line in chosen)
    print("Weak-match and supporting passage checks passed")

    # Preserve context for dependent sentences while keeping display excerpts short.
    lead = "The archive holds a compressed summary of older messages."
    detail = "It is stored in a separate disk cache."
    context = lead + " " + detail
    rows = [(1, hosted_reader.meta[key], 1, context)]
    selected = select(hosted_reader, "Where is the summary stored?", rows, 1)
    assert selected[0][1] == context

    # Two overlapping excerpts can carry different evidence despite sharing the best line.
    second = "The summary is indexed using the timestamp of its first message."
    overlapping = [(1, hosted_reader.meta[key], 1, lead), (1, hosted_reader.meta[key], 1, lead + " " + second)]
    selected = select(hosted_reader, "What happens to the compressed summary of older messages?", overlapping, 2)
    assert len({focus for _, focus in selected}) == 2
    assert all(focus in row[3] and len(focus) <= 310 for row, focus in selected)
    print("Dependent sentence and overlap checks passed")

# Provider-selected spans can refine focus but cannot change the source or its number.
sentence = "The second method achieved 74% accuracy."
windows = [dict(n=1, quote="Earlier results. " + sentence, focus="Earlier results."), dict(n=2, quote="Unrelated.")]
body, selected = bind_quotes("Accuracy was 74% [1].\nEVIDENCE [1] " + sentence, windows)
assert body == "Accuracy was 74% [1]." and selected[0]["focus"] == sentence
assert windows[0]["focus"] == "Earlier results."
assert not bind_quotes("Claim [2].\nEVIDENCE [2] " + sentence, windows)[0]
assert not bind_quotes("Claim [1].\nEVIDENCE [1] " + sentence.replace("74%", "95%"), windows)[0]
print("Bound citation spans passed")

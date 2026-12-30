import json

import pytest
from typer.testing import CliRunner

from rpa.answer import Evidence, check
from rpa.cli import app
from rpa.library import find_section
from rpa.models import PaperMeta, ParsedPaper

from .conftest import ScriptedLLM


@pytest.mark.parametrize("question, count", [("MemGPT accuracy", 1), ("Compare MemGPT and Zep", 2)])
def test_extracts_verified_passages_without_a_provider(client, question, count):
    llm = ScriptedLLM()
    c = client(llm, local_only=True)
    assert c.get("/v1/capabilities").json()["local_only"]
    result = c.post("/v1/ask", json={"question": question}).json()
    assert result["mode"] == "local" and not llm.calls
    citations = result["answer"]["citations"]
    assert len({item["paper_id"] for item in citations}) == count
    assert all(item["verified"] and item["page"] for item in citations)


def test_unknown_topic_does_not_invent_support(client):
    result = client(local_only=True).post("/v1/ask", json={"question": "xyzzyqwx"}).json()
    assert result["answer"]["status"] == "not_found"


def test_no_sections():
    paper = ParsedPaper(meta=PaperMeta(paper_id="1", title="x"), pages=1, sections=[], chunks=[])
    assert find_section(paper, "Introduction") is None


@pytest.mark.parametrize("args", [["--workers", "0"], ["--only", "unknown"]])
def test_invalid_ingest_arguments(args):
    assert CliRunner().invoke(app, ["ingest", *args]).exit_code == 2


def test_empty_collection_is_not_ready(client, box):
    for key in box.papers:
        box.index.remove(key)
    assert client().get("/readyz").status_code == 503


@pytest.mark.parametrize("status", ["invalid", [], None])
def test_invalid_provider_status_does_not_crash(status):
    answer, problems = check(json.dumps(dict(status=status, answer="x", citations=[])), Evidence())
    assert answer.status == "unsupported" and problems


def test_pdf_discretionary_breaks_do_not_change_quotes():
    from rpa.answer import quote_in

    assert quote_in("physical memory and disk", "physical mem\x02ory and disk")
    assert not quote_in("achieved 94.8%", "achieved 94\x008%")


def test_trace_tool_argument_names(tmp_path):
    from rpa.trace import Trace

    with Trace("q", "agent", tmp_path) as trace, trace.step("tool", "unknown", name="x", kind="y") as step:
        assert step.name == "unknown" and step.input == {"name": "x", "kind": "y"}


def test_local_only_blocks_paid_evaluation(client, tmp_path):
    from rpa.evaluation.run import Run, run

    assistant = client(local_only=True).app.state.assistant
    with pytest.raises(ValueError, match="disabled"):
        run(assistant, [], Run(tmp_path), ["agent"], lambda row: None)


def test_two_facts_on_one_page_keep_distinct_citations(client, monkeypatch):
    from rpa.models import Chunk

    first = "The system stores past observations in a persistent database."
    second = "A separate controller decides which records to retrieve."
    chunk = Chunk(
        chunk_id="p1",
        paper_id="2310.08560",
        title="MemGPT",
        page=2,
        section="Setup",
        text=first + " " + "Unrelated details are omitted here. " * 20 + second,
    )
    monkeypatch.setattr("rpa.local._sources", lambda *_: [chunk])
    result = client(local_only=True).post(
        "/v1/ask", json={"question": 'MemGPT "past observations" and "separate controller"'}
    )
    answer = result.json()["answer"]
    assert answer["status"] == "answered"
    a, b = answer["citations"]
    assert a["verified"] and b["verified"] and a["n"] != b["n"]
    assert first in a["quote"] and second in b["quote"]


def test_unanswered_part_is_visible(client):
    result = client(local_only=True).post("/v1/ask", json={"question": "MemGPT accuracy; Zep xyzzyqwx"})
    answer = result.json()["answer"]
    assert answer["status"] == "partial"
    assert "not found" in answer["text"]


def test_comparison_keeps_each_papers_measurements_separate(client, monkeypatch):
    from rpa.models import Chunk

    def sources(box, paper, exact):
        speed, correct = ("14", "83") if paper.short == "MemGPT" else ("31", "96")
        return [
            Chunk(
                chunk_id=f"{paper.short}/{n}",
                paper_id=paper.paper_id,
                title=paper.title,
                section="Results",
                page=n,
                text=line,
            )
            for n, line in enumerate(
                [
                    f"Median runtime for each batch was {speed} milliseconds.",
                    f"The classifier was correct on {correct}% of cases.",
                ],
                1,
            )
        ]

    monkeypatch.setattr("rpa.local._sources", sources)
    c = client(local_only=True)
    monkeypatch.setattr(c.app.state.assistant.box.index, "search", lambda *_: [])
    result = c.post("/v1/ask", json={"question": "Compare MemGPT and Zep on latency and accuracy."})
    answer = result.json()["answer"]
    assert answer["status"] == "answered"
    cites = answer["citations"]
    assert len(cites) == 4 and all(c["verified"] for c in cites)
    assert {(c["paper_id"], c["page"]) for c in cites} == {
        (key, page) for key in ("2310.08560", "2501.13956") for page in (1, 2)
    }

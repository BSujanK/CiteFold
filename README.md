<div align="center">
  <a href="https://citefold.vercel.app/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
      <img src="docs/assets/logo-light.svg" width="320" alt="CiteFold">
    </picture>
  </a>

### Ask a paper. Get the page.

Search research papers, compare findings, and check each quote against the original PDF.

**[Try CiteFold](https://citefold.vercel.app/)** &nbsp; · &nbsp; [Run locally](#run-locally) &nbsp; · &nbsp; [Reproduce the results](#reproduce-the-results) &nbsp; · &nbsp; [Guide](docs/GUIDE.md)

[![Build and tests](https://github.com/BSujanK/CiteFold/actions/workflows/ci.yml/badge.svg)](https://github.com/BSujanK/CiteFold/actions/workflows/ci.yml)
[![Python 3.12 and 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776ab)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/License-MIT-ff5924)](LICENSE)

</div>

[![CiteFold shows the Voyager question beside the matching sentence highlighted on page six](docs/assets/voyager.png)](https://citefold.vercel.app/)

## Why CiteFold exists

You remember a result, but you need the sentence that supports it. A paper title gets you partway there. CiteFold shows the passage, the page, and the surrounding text so you can decide whether the claim holds up.

Try **Which embedding model did Voyager use for its skill library?** The authors mention three models in one sentence. Open [page 6](https://arxiv.org/pdf/2305.16291#page=6) and you can see which two handled text completion and which one, `text-embedding-ada-002`, handled embeddings.

## What makes it useful

- **Check a quote in place.** Select a citation to open the PDF with the relevant lines highlighted. Expand **Read surrounding text** to see what the authors said before and after it.
- **Compare findings across papers.** Ask about specific differences, such as how MemGPT and Zep store conversations. Each quote links to its own source.
- **Choose how you search.** Local search returns passages without an API key. Connect Gemini or Groq for a written answer. Your question and selected excerpts go to that provider, and charges may apply.
- **Take the evidence with you.** Download a Markdown note with the answer, quotes, and page links.

The [starting library](corpus/papers.yaml) contains **25 papers and 541 pages** on memory in AI agents. You can change the library on your own machine. A quote can be genuine and still be used incorrectly. Check the surrounding argument and any table labels before citing it.

## Run locally

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Use Python 3.12 or 3.13. The web interface is included.

```sh
git clone https://github.com/BSujanK/CiteFold.git
cd CiteFold
uv sync --locked --python 3.12
```

Create a file named `.env` in the project folder with these two lines.

```dotenv
RPA_PLAIN_PDF=true
RPA_LOCAL_ONLY=true
```

Download the papers and search model, build the search index, then start the server.

```sh
uv run rpa ingest
uv run rpa serve
```

Open [localhost:8000](http://127.0.0.1:8000) and try the Voyager question above. The first setup needs internet access. To change the collection, edit [corpus/papers.yaml](corpus/papers.yaml) and run `uv run rpa ingest` again.

For written answers, replace `RPA_LOCAL_ONLY=true` with `RPA_DEFAULT_LOCAL=true`, restart the server, and [connect a provider](docs/GUIDE.md#connect-a-provider-in-the-browser). Keep your key out of Git.

## Reproduce the results

Use the original library and the settings above. Stop the local server first so the evaluation can open the index. No provider key is required.

```sh
uv run python evals/displayed.py
```

The [development set](evals/retrieval_dev.yaml) asks about 36 facts twice, once in the paper’s wording and once in plain language. The local reader showed the target text in a verified short quote for **41 of 72 searches**. We used these questions to improve search.

The [separate evaluation](evals/questions.yaml) asks for ten individual facts and ten comparisons. A comparison counts only when **every required quote** appears in the correct paper. Ten more questions need papers outside the library and are excluded from these local checks.

| Reader | Single facts | Complete comparisons |
|---|---:|---:|
| Local, short quotes | 7/10 | 1/10 |
| Local, including surrounding text | 9/10 | 3/10 |
| Hosted build, selected sentences | 7/10 | 3/10 |
| Hosted build, including surrounding text | 10/10 | 10/10 |

The last row means the required words were available to inspect. The shorter selections still miss evidence. These checks measure text matches, not whether a generated answer is correct.

To repeat the hosted results, [build the hosted reader](deploy/vercel/README.md), then run `uv run python evals/hosted_evidence.py`. It tests the staged API on your machine with the full search budget. [See the measurement details](docs/RETRIEVAL.md#what-readers-actually-see).

## Development

```sh
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```

For interface changes, use Node.js 24 and run the following commands. The build updates the web files shipped with Python.

```sh
npm --prefix web ci
npm --prefix web run lint
npm --prefix web test
npm --prefix web run build
```

[Operator guide](docs/GUIDE.md) · [Additional evaluations](evals/README.md) · [PDF reading limitations](docs/PARSING_QA.md)

CiteFold is released under the [MIT License](LICENSE). Research papers retain their original licenses.

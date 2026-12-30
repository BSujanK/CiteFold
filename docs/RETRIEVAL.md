# Choosing how to search

## Full server retrieval update

The hybrid search now combines the original query with searches scoped to named papers and alternative research
terms. Comparisons interleave results by paper and topic. Search terms never become evidence.

| Index | Cutoff | Before | After | Paper wording | Plain language | Mean time before / after |
|---|---:|---:|---:|---:|---:|---:|
| Docling | 8 | 54/72 | 58/72 | 34/36 | 24/36 | 34 / 96 ms |
| Docling | 12 | 59/72 | 67/72 | 36/36 | 31/36 | 35 / 105 ms |
| Plain PDF | 8 | 44/72 | 49/72 | 31/36 | 18/36 | 35 / 100 ms |
| Plain PDF | 12 | 49/72 | 62/72 | 33/36 | 29/36 | 34 / 98 ms |

These are paired local runs on 1,751 Docling and 1,790 plain PDF chunks. Extra searches cost time and can
displace a good match at smaller cutoffs. The vocabulary was tuned on this development set. Neither the separate
Vercel ranker nor generated answers were scored here. To repeat, run `rpa eval retrieval` with `RPA_TOP_K`
set to 8 and 12 on each index. Compare the hybrid row with commit `2da2293`.

For generated answers, CiteFold checks decimal values and selected units against the citations in each sentence.
A mismatch triggers a correction attempt and can leave only passages for review. Equivalent unit conversions
may be rejected. A matching number alone cannot verify its row label, comparison direction or interpretation.

## What readers actually see

A hit requires a verified quotation from the correct paper containing the target text under
CiteFold's layout normalization. Search results, short citations and the surrounding source
passages have separate scores. Only the short quote is used to check a reported measurement.

On the plain PDF index, short citation hits rose from 33 to 41 of 72 development queries
(nine gains and one loss). Paper wording improved from 22 to 27 of 36 and plain language
from 11 to 14 of 36. Mean reciprocal rank rose from 0.275 to 0.337. Quotes averaged 29.6
words. End-to-end local runs averaged 111 to 147 ms per question on the test machine.
These questions informed the ranking changes.

The frozen set contains 10 single-fact questions and 10 comparisons with 21 reference quotes.
A complete comparison requires every reference quote in its own paper. The other 10 questions
require external papers and were excluded. These are repeated regression checks on a small set.

| Reader and evidence checked | Single facts | Individual comparison quotes | Complete comparisons |
|---|---:|---:|---:|
| Full server, local short quotes | 7/10 | 6/21 | 1/10 |
| Full server, including surrounding text | 9/10 | 11/21 | 3/10 |
| Staged hosted reader, selected sentences | 7/10 | 10/21 | 3/10 |
| Staged hosted reader, including surrounding text | 10/10 | 21/21 | 10/10 |

The hosted reader uses a different index and a 12-passage budget here. Its sentence score
counts only explicit server selections. The interface can also select text when none is supplied.
Expanding **Read surrounding text** exposes the source window. A match somewhere in that window
does not establish that the reader chose the correct sentence or that the answer follows.
Exact matching can also miss equivalent evidence. Neither test calls a live provider.

Run from the project root after plain PDF ingestion with the embedded index closed elsewhere.
Set `RPA_PLAIN_PDF=true` and run `uv run python evals/displayed.py` to exercise
`Assistant.ask` and write normal run traces. For the staged hosted reader, run
`uv run python evals/hosted_evidence.py` after staging the papers and ranking models.
This uses the local provider and the full lookup budget through the streaming API.

## Original study

The following results and conclusions describe the earlier retrieval implementation.

**Data.** 36 facts drawn from randomly sampled passages, each asked for in two ways, so 72 queries. They are separate
from the 30 evaluation questions. A query counts as found when a passage holding the fact is among the results.
**Rule**, written before measuring: the method that finds the most in its top 8 wins, and a simpler one wins if it is
within 2 queries.

| Method | Keyword queries | Plain queries | All | Mean reciprocal rank | ms per query |
| --- | --- | --- | --- | --- | --- |
| Dense (bge-small) | 26/36 | 17/36 | 43/72 | 0.33 | 32 |
| BM25 | 35/36 | 11/36 | 46/72 | 0.42 | 5 |
| **Original hybrid** | 35/36 | 19/36 | **54/72** | 0.42 | 29 |
| Hybrid + reranker | 33/36 | 20/36 | 53/72 | 0.50 | about 800 |

The embedded store and a Qdrant 1.21.0 server give the same counts. Times come from a 4-core CPU and vary with load.

## The first test set was biased

At first there were only the keyword queries. They were written while looking at the passage, so they borrowed its
words. BM25 and hybrid tied at 35/36, and the rule would have picked BM25 as the simpler. Students who have not read
the paper do not know its words, so a second phrasing without them was added for every fact. On those, BM25 finds 11 of
36 and hybrid 19.

## A larger embedding model

bge-base against bge-small, both as hybrid search cut at 8 results from a search of 16: 57/72 against 55/72. That is
within 2, so the smaller model stays. The larger one took 301 s to index the papers instead of 85 s, and about 80 ms per
query.

## How many passages

| Passages returned | Keyword | Plain | All | Characters |
| --- | --- | --- | --- | --- |
| 8 | 35/36 | 19/36 | 54/72 | 8,000 |
| **12, used** | 36/36 | 23/36 | **59/72** | 11,900 |
| 16 | 36/36 | 26/36 | 62/72 | 15,900 |

This had no rule set in advance; 12 is a judgement. The first four extra passages add 5 found queries for about 1,000
tokens, and the next four add 3. Plain RAG and the agent use the same number, so the choice favours neither.
`RPA_TOP_K` changes it.

## What this means for the agent

With 12 passages, one search still misses 13 of the 36 plainly worded facts. For the plain queries missed in the top 8,
the right paper was always among the results and only the passage was wrong. That is the case `read_section` is for.
Whether it is worth its cost is for the evaluation to say.

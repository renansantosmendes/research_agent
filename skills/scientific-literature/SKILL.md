---
name: scientific-literature
description: Answer a research question with verifiable references from open scientific databases (OpenAlex, Crossref, Europe PMC, DBLP, PubMed), including citations and references of key papers. Use when the user asks for a literature review, related work, references or DOIs for a question, the state of the art across fields, or which papers cite or are cited by a given paper.
---

# Scientific literature

Use this skill to answer a research question with papers from several open
databases. Every paper in the answer must come from a tool result, with its DOI
or link.

## Tools

- `search_literature(question, sources, limit)`: searches the databases in
  parallel and returns merged papers, most cited first. `sources` is a list from
  `openalex`, `crossref`, `europe_pmc`, `dblp` and `pubmed`; leave it empty to
  query all of them. `limit` is 1 to 10 papers per database. The result has
  `papers`, `errors` (the databases that failed, with the reason) and
  `sources_queried`.
- `get_citations(doi, direction, limit)`: lists the DOIs that cite a paper
  (`citations`) or that the paper cites (`references`), from OpenCitations. It
  returns `total`, which can be very large for popular papers, and up to `limit`
  DOIs (1 to 100).
- `read_paper_pdf(url, max_chars)`: downloads an open-access PDF from its `pdf_url`
  and returns the Markdown text of the first pages (up to 40 pages), cut to
  `max_chars` (up to 40,000). The result says whether the text was cut.
- File tools: `write_file` and `read_file`. Reports go in `/reports/` only.

Each paper record has `title`, `authors`, `year`, `doi`, `abstract`, `url`,
`pdf_url` (when an open copy exists), `citations` (when known) and `source`.

## Steps

1. **Plan the queries.** Turn the question into two or three English queries with
   the key terms. Databases index English best.
2. **Search.** Call `search_literature` once per query, with `limit` between 5 and
   8. Use all sources unless the question is clearly about one field: `pubmed` and
   `europe_pmc` for biomedicine, `dblp` for computer science.
3. **Check the errors.** If a database failed, list it in the report with the
   reason. A failed database is not evidence that no papers exist. Some databases
   block automated requests (DBLP sometimes does), so do not retry them in a loop.
4. **Select.** Keep the 5 to 10 papers most relevant to the question, judging by
   title and abstract. Prefer papers found by more than one source.
5. **Check the links of key papers.** For the 2 or 3 most relevant papers, call
   `get_citations` for `citations` and for `references` with `limit` 10. Report
   the totals and the most relevant related DOIs. Do not claim that a related DOI
   is about the topic unless its title or abstract says so; to learn its title, use
   `search_literature` with that title, or say that it was not verified.
6. **Read the evidence.** For the selected papers that have a `pdf_url`, call
   `read_paper_pdf` (up to 3 papers, to keep the context small). Extract the
   methodology, the results and the stated limitations from the full text. For
   papers without a `pdf_url`, or where the download failed, use the `abstract`
   field only and say so. Mark every claim as coming from the full text or from
   the abstract.
7. **Write the report** to `/reports/<short-topic-slug>.md`, with these sections:
   - `# <Question>`
   - `## Summary`: what the papers say, in one paragraph.
   - `## Papers`: a table with title, first author and "et al.", year, DOI, the
     sources that found it, and citation count when known.
   - `## Findings`: a short list, one item per paper, with the DOI in brackets:
     method, main results and limitations. Mark each item as full text or abstract.
   - `## Citation network`: the totals and the related DOIs of the key papers.
   - `## Limitations`: the databases that failed, the papers read only by their
     abstracts, and any gap the search found.
   - `## Search log`: the queries, the sources and the date.
8. **Answer** in the language of the user's question, with a short summary and the
   path of the report.

## Rules

- Cite only DOIs and titles returned by the tools. Never invent a reference.
- Say which claims come from abstracts and which were not checked.
- If a search returns no papers, say so and suggest a broader or different query.
- Keep the report under about 1000 words.

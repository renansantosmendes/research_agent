---
name: arxiv-research
description: Research a topic in arXiv papers and write a short literature report. Use when the user asks for papers, a literature review, the state of the art, or sources on a scientific or technical topic that arXiv covers.
---

# arXiv research

Use this skill to find arXiv papers on a topic and write a report that cites only
the papers the search returned.

## Tools

- `search_arxiv(query, max_results)`: searches arXiv and returns a JSON list. Each
  item has `arxiv_id`, `title`, `authors`, `published`, `summary`, `abs_url` and
  `pdf_url`. `max_results` goes from 1 to 25.
- File tools: `write_file` and `read_file`. Reports go in `/reports/` only.

## Steps

1. **Plan the queries.** Turn the user's topic into two or three English queries with
   the key terms. arXiv is indexed in English, so translate the topic when needed.
2. **Search.** Call `search_arxiv` once per query, with `max_results` between 5 and 10.
   Stop after at most 6 searches for one topic, so arXiv is not overloaded.
3. **Select.** Merge the results and remove duplicates by `arxiv_id`. Keep the 5 to 10
   papers most relevant to the topic, judging by title and summary.
4. **Read the summaries.** Use only the `summary` field returned by the search. Do not
   claim results that the summaries do not state.
5. **Write the report** to `/reports/<short-topic-slug>.md`, with these sections:
   - `# <Topic>`
   - `## Summary`: one paragraph on what the papers say about the topic.
   - `## Papers`: a table with title, authors (first author and "et al." when there are
     more than three), year, arXiv id and link to the abstract.
   - `## Themes`: two to four recurring ideas or methods across the papers.
   - `## Open questions`: what the papers leave unsolved, based on their summaries.
   - `## Search`: the queries used and the date of the search.
6. **Answer** in the language of the user's request, with a short summary of the
   findings and the path of the report file.

## Rules

- Cite only papers returned by `search_arxiv`. Never invent titles, authors, years or
  arXiv ids.
- If a search fails, say so in the answer and do not write a report from memory.
- If no relevant papers are found, say that and suggest a narrower or different query.
- Keep the report under about 800 words.

## Example

User: "Quero um levantamento sobre redes neurais em grafos para previsão de séries
temporais."

1. Queries: `graph neural networks time series forecasting`, `spatio-temporal graph
   neural network forecasting`.
2. Two `search_arxiv` calls with `max_results` 8.
3. Merge, remove duplicates, keep 7 papers.
4. Write `/reports/redes-neurais-em-grafos-series-temporais.md`.
5. Answer in Portuguese with the summary and the report path.

# Adding a new software entry

Add new resources to `README.md`, under the most relevant existing section. Keep the entry to one Markdown bullet and follow the style of the surrounding examples.

Before requesting review, follow the [contributor LLM prompt](CONTRIBUTING.md#prompt-to-copy) and [usability rubric](USABILITY.md). Assess every new or replaced external README link, including supporting links. Prepare one report per URL. Leave the personal evidence check and confirmation to the contributor.

## Required information

- Link the software name to its canonical GitHub repository URL. Prefer the repository over a project, documentation, package-index, or organisation page.
- Add a short, factual description after `->`. Explain what the software does and, where useful, name its main language or framework.
- If the software has an associated paper, include the paper's full, exact title and link it to the publisher, DOI, or arXiv page. Including the title makes the paper searchable with `Control+F`.
- Preserve the project's official spelling and capitalisation.

For a green project without a paper:

```markdown
* 🟢 [ProjectName](https://github.com/owner/repository) -> A concise description of the software and its relevance to satellite or aerial imagery ML.
```

For a green project with a paper:

```markdown
* 🟢 [ProjectName](https://github.com/owner/repository) -> A concise description. Paper: [Full Paper Title](https://doi.org/...)
```

For yellow or red, use the corresponding light and append a specific 3–10 word note, for example `· *Requires an API key.*`. Leave green and unrated entries free of assessment notes. For each project, match the README name, URL, rating and comment in [USABILITY.csv](USABILITY.csv). Keep the full reasoning and sources in the CSV.

## Before finishing

- Search `README.md` for the project, repository URL, and paper title to avoid duplicates.
- Confirm the entry is in the best matching section; only add a new section when none of the existing sections fits.
- Check that every URL is complete and that the Markdown renders as a single bullet.
- Within each heading keep 🟢 green, 🟡 yellow, 🔴 red, then unmarked. Preserve order within each group.
- Run `python3 -I -m unittest discover -s .github/scripts`.

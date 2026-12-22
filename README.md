# anshulsc.github.io

Personal academic portfolio of **Anshul Singh** — publications, projects, course
notes, and a photo gallery. Fully static, hand-authored HTML/CSS/JS with no
build step; hosted on **GitHub Pages** (custom domain in `CNAME`), so pushing to
`main` is the deploy.

## Layout

- `index.html`, `books.html`, `gallery.html` — top-level pages
- `css/` — `studio.css` styles every page, day and night; course chapters add
  `writing/shared/plain.css` for maths, tables and figures
- `js/` — site scripts (theme, notes gate)
- `images/`, `data/` — imagery and served PDFs (CV, posters, slides);
  `images/studio/` holds the drawings, one day and one night version of each
- `writing/` — the writing section (`writing/index.html` is its index).
  Course series live in the four capital-word dirs (`deep-gen/`,
  `reinforce-llms/`, `cs294-158/`, `reading/`), standalone posts as one folder
  each (`fl/`, `ddp/`, `iit-research/`, `dic-research/`), and `shared/` is the
  shared engine (chapter skin + renderer)

Draft/lecture sources (`writing/*/draft-notes/`, `my_notes/`, `raw/`,
`waterloo-ml/`) and
the scripts that make the drawings (`tools/drawings/`) are gitignored — local working material, deliberately not published.

## Preview locally

```
python3 -m http.server 8000   # then open http://localhost:8000/
```

Contributor/agent docs live in `CLAUDE.md` and `writing/shared/WORKFLOW.md`.

# Changelog

## 2026-12 — Documentation, tests and export fix

- Moved data-processing and statistics functions from `app.py` into `analytics.py` (no behaviour change) so they can be tested.
- Fixed: Excel export silently merged datasets into one sheet when two dataset names became identical after sanitising (e.g. `Survey (2)` and `Survey 2`, or a dataset named `Summary`). Sheet names are now unique.
- Uploaded file names and dataset names are HTML-escaped before being displayed.
- Files with no data rows are skipped with a warning.
- The AI tab now states what data is sent to the OpenAI API.
- Added `xlrd` (required for `.xls` uploads); removed unused `wordcloud`, `scipy` and `statsmodels`.
- Added pytest suite, GitHub Actions workflow, synthetic sample data, `SECURITY.md` and a rewritten README.

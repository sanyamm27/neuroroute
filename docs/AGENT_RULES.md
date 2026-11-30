# AI Assistant Rules

Every AI assistant working on this repository must follow these rules:

- Stay within the current task; do not add features that were not requested.
- Do not rename modules, files or schema fields without a new entry in `docs/DECISIONS.md`.
- Never hardcode API keys or secrets; use environment variables.
- Never invent, estimate or hardcode benchmark results; every reported number must come from a script run saved to a file.
- After each task, update `docs/TASKS.md` and add a `docs/CHANGELOG.md` entry.
- Add or update tests for new behavior.
- If something is ambiguous, ask me instead of guessing.
- Disclose any third-party model, API, dataset or library used in `docs/DISCLOSURES.md`.

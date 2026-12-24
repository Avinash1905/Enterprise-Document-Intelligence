# Contributing to Enterprise Document Intelligence

Thank you for contributing to **Enterprise Document Intelligence** (`edi`).

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For the web console:

```bash
cd frontend
npm install
npm run dev
```

## Running Tests

```bash
# Python test suite
pytest

# Frontend typecheck and tests
cd frontend
npm run typecheck
npm test
```

## Branch & Pull Request Workflow

1. Create a focused branch from `main` (for example, `feat/short-description` or `fix/issue-name`).
2. Keep changes minimal, well-typed, and scoped to `src/edi/`, `frontend/src/`, `tests/`, or `docs/`.
3. Follow [Conventional Commits](https://www.conventionalcommits.org/) for PR titles and commit messages.
4. Open a pull request against `main`, complete the PR checklist, and squash-merge after review.

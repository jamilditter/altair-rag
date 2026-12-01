# Contributing

```bash
pip install -e ".[dev]"
make lint test      # same checks CI runs; no network, models, or API key needed
```

- **Retrieval changes** (chunking, models, fusion, top-k): run `altair-rag eval` before and after and paste both tables in the PR.
- **New failure cases:** add them to `eval/golden_set.jsonl` (`expected_sources` are substrings of chunk `source`).
- Keep tests offline: use the fakes in `tests/conftest.py` rather than downloading models or calling the API.

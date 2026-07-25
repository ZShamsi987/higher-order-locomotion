# Contributing

Create a focused branch, add tests for behavioral changes, and keep the domain-neutral core free of adapter terminology. Public functions need type annotations and docstrings. New missing-data behavior must be explicit in result metadata.

```bash
python -m pip install -e '.[dev]'
pre-commit install
ruff check .
mypy src/topocycle
pytest
```

When adding a topology operation, test orientation reversal, node relabeling, boundary identity, and numerical tolerances. When adding a descriptor or scenario, preserve undefined runs rather than filtering or imputing them silently.


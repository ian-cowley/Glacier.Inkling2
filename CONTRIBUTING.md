# Contributing to Glacier.Inkling2

Thank you for contributing to Glacier.Inkling2.

## Getting Started

- Python 3.10+
- PyTorch / PEFT only for optional LoRA fine-tuning scripts

Build and test locally:

```bash
python -m py_compile *.py
python -m unittest discover -s . -p "test_*.py" -v
```

## Development Workflow

1. Fork the repository on GitHub.
2. Create a feature branch from `main` (`fix/<slug>`, `feat/<slug>`, or `docs/<slug>`).
3. Run the local build and test commands above before opening a Pull Request.
4. Never commit API keys, tokens, `.env` files, or personal local paths.

## Code Standards

- Keep proxy and evaluation scripts free of hardcoded local paths or credentials.
- Add unit tests in `test_*.py` for every bug fix or new feature.

## Pull Request Process

1. Open an issue describing the bug or enhancement.
2. Reference the issue in your Pull Request (`Fixes #<number>` or `Closes #<number>`).
3. Verify all GitHub Actions checks pass cleanly.

## License

By contributing, you agree that your contributions are licensed under the MIT License (`LICENSE`).

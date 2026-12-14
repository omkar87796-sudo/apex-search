# Contributing to Apex Search

Thank you for your interest in contributing to Apex Search! This document provides guidelines for contributing to the project.

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## How to Contribute

### Reporting Bugs

Before creating a bug report, please check the [existing issues](https://github.com/yourorg/apex-search/issues) to see if the problem has already been reported.

When creating a bug report, please include:
- A clear and descriptive title
- Steps to reproduce the issue
- Expected behavior vs actual behavior
- Environment details (OS, Python version, Docker version)
- Relevant logs or error messages

### Suggesting Enhancements

Enhancement suggestions are welcome! Please create an issue with:
- A clear description of the proposed enhancement
- Use cases and motivation
- Possible implementation approach

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and linting (`make check`)
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## Development Setup

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- uv (recommended) or pip

### Quick Start

```bash
# Clone the repository
git clone https://github.com/yourorg/apex-search
cd apex-search

# Install dependencies
make install

# Start development stack
make up-minimal

# Run tests
make test

# Run linting
make lint
```

## Code Style

We use:
- **ruff** for linting and formatting (line length: 100)
- **mypy** for type checking
- **pytest** for testing

Run all checks:
```bash
make check
```

## Project Structure

```
apex-search/
├── apex_search/           # Main package
│   ├── api/              # FastAPI routes
│   ├── core/             # Core search logic
│   ├── providers/        # External API providers
│   ├── models/           # Pydantic models
│   ├── cli.py            # CLI commands
│   ├── config.py         # Configuration
│   └── main.py           # FastAPI app
├── docker/               # Dockerfiles
├── tests/                # Test suite
├── eval/                 # Evaluation benchmarks
├── docs/                 # Documentation
├── scripts/              # Operational scripts
├── monitoring/           # Prometheus/Grafana config
├── docker-compose.yml    # Full stack
├── docker-compose.minimal.yml
├── Makefile
├── pyproject.toml
└── README.md
```

## Writing Tests

- Place tests in the `tests/` directory
- Follow the naming convention `test_*.py`
- Use pytest fixtures for database sessions
- Aim for >80% coverage on core modules

```bash
# Run tests with coverage
make test-cov
```

## Adding a New Search Provider

1. Create a new provider in `apex_search/providers/`
2. Implement the standard interface (search, extract, crawl, map)
3. Add provider to the fallback cascade in `apex_search/core/fallback.py`
4. Add configuration options in `apex_search/config.py`
5. Update documentation

## Documentation

- Update README.md for user-facing changes
- Add docstrings to all public functions/classes
- Update API docs in `docs/` for new endpoints

## Release Process

Releases are automated via GitHub Actions on merge to main:
1. CI passes
2. Docker images built and pushed
3. Integration tests run
4. GitHub Release created

## Getting Help

- [GitHub Discussions](https://github.com/yourorg/apex-search/discussions) for questions
- [GitHub Issues](https://github.com/yourorg/apex-search/issues) for bugs/features
- Check existing [documentation](https://docs.apex-search.dev)

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- CONTRIBUTORS.md file

Thank you for contributing to Apex Search!
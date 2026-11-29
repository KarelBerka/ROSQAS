# Contributing to ROSQAS 🚀

Thank you for your interest in contributing to **ROSQAS**! We welcome contributions from computational chemists, physicists, software engineers, and students.

## How to Contribute

### 1. Reporting Bugs & Asking Questions
- Please check existing [GitHub Issues](https://github.com/KarelBerka/ROSQAS/issues) before opening a new issue.
- When filing a bug report, please provide:
  - Operating system and Python version.
  - Minimal reproducible example (SMILES strings, calculator, runtime parameters).
  - Full traceback and error messages.

### 2. Suggesting New Features or Potential Calculators
- Open a GitHub issue labeled with `enhancement`.
- Describe the scientific rationale, mathematical details, and potential integration with the ASE calculator interface.

### 3. Submitting Pull Requests (PRs)
1. **Fork** the repository and create a new feature branch:
   ```bash
   git checkout -b feature/my-new-feature
   ```
2. **Install development dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```
3. **Write and run tests**:
   Ensure all existing and new unit tests pass:
   ```bash
   pytest -v tests/
   ```
4. **Code style**:
   - Write clean, PEP 8 compliant code with descriptive variable names and type annotations.
   - Include docstrings explaining parameters, return values, and mathematical units.
5. **Submit PR**:
   Open a pull request targeting the `main` branch with a clear description of the modifications.

## Community Standards

ROSQAS follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project, you agree to abide by its terms.

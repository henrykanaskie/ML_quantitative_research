"""
Packaging for the Monte Carlo Portfolio Risk Engine.

    pip install -e . && pip install -r requirements.txt

The editable install is what makes `from src.data import ...` resolve the same
way from pytest, a notebook, or the CLI — the tests already import through the
`src.` prefix, so the package name stays `src` rather than being renamed here.

Dependencies are read from the requirements files so there is exactly one place
to bump a version.
"""

from pathlib import Path

from setuptools import setup

HERE = Path(__file__).parent


def read_requirements(name: str) -> list[str]:
    """Requirement lines from a pip requirements file, minus comments/blanks."""
    path = HERE / name
    if not path.exists():
        return []
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith(("#", "-"))]


setup(
    name="mc-portfolio-risk",
    version="0.1.0",
    description=(
        "Monte Carlo portfolio risk engine — reports outcome distributions and "
        "tail risk, not return predictions."
    ),
    long_description=(HERE / "CLAUDE.md").read_text() if (HERE / "CLAUDE.md").exists() else "",
    long_description_content_type="text/markdown",
    author="henrykanaskie",
    url="https://github.com/henrykanaskie/ML_quantitative_research",
    # Listed explicitly: `find_packages()` would also sweep up quant_venv/ and
    # config/, and config/ holds credentials that must never be packaged.
    packages=[
        "src",
        "src.engines",
        "pipelines",
        "pipelines.ingest",
        "pipelines.filters",
        "research",
        "research.correlation",
    ],
    python_requires=">=3.11",
    install_requires=read_requirements("requirements.txt"),
    extras_require={"dev": read_requirements("requirements-dev.txt")},
    entry_points={"console_scripts": ["mc-risk = src.cli:main"]},
    zip_safe=False,
)

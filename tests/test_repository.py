
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_repository_readme_exists():
    assert (ROOT_DIR / "README.md").is_file()


def test_project_template_exists():
    assert (ROOT_DIR / "Project-Templates" / "Python-AI-Project" / "pyproject.toml").is_file()


def test_main_categories_exist():
    categories = [
        "Machine-Learning",
        "Deep-Learning",
        "Computer-Vision",
        "NLP-and-LLMs",
        "AI-Automation",
        "Data-Science",
    ]

    for category in categories:
        assert (ROOT_DIR / category).is_dir()

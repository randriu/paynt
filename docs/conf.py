"""The website of PAYNT: the notebooks of examples/, run by Sphinx.

See docs/README.md.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/randriu/paynt"

project = "PAYNT"
author = "the PAYNT developers"
project_copyright = "the PAYNT developers"
extensions = ["myst_nb", "sphinx_copybutton"]
# the start page of the folder on GitHub, and the files that the pages link to there
exclude_patterns = ["README.md", "models", "**/*.ipynb", "**/.ipynb_checkpoints"]

nb_execution_mode = "force"
nb_execution_timeout = 300
nb_execution_raise_on_error = True
nb_merge_streams = True
myst_enable_extensions = ["dollarmath"]

html_theme = "sphinx_book_theme"
html_title = "PAYNT"
html_theme_options = {"repository_url": REPOSITORY, "use_repository_button": True, "use_issues_button": True, "show_toc_level": 2, "navbar_persistent": []}


def adapt_page(app, docname, source):
    """Let the links to files that are not pages lead to GitHub, and offer each page as a notebook."""
    folder = (Path(app.srcdir) / docname).parent

    def link(match):
        path = (folder / match[1]).resolve()
        return f"]({REPOSITORY}/tree/master/{path.relative_to(ROOT)})" if path.exists() else match[0]

    source[0] = re.sub(r"\]\(((?!https?:)[^)#]+(?<!\.md))\)", link, source[0])
    if docname != "index":
        source[0] += f"\n\n---\n\nThis page is a notebook: {{nb-download}}`download it <{Path(docname).name}.ipynb>`.\n"


def setup(app):
    app.connect("source-read", adapt_page)

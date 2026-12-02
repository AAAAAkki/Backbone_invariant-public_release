# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

import json
import os
import shutil
import sys
from pathlib import Path

from sphinx.application import Sphinx

#: docs/source, and the root of the repository.
DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parents[1]

# Document bri from this checkout, also where it is not installed. The
# notebooks run in a kernel of their own, which gets it from PYTHONPATH.
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
)

import bri  # noqa: E402

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "Backbone-Rigid-Invariant"
copyright = "2024–2026, Ziqiu Jiang"
author = "Ziqiu Jiang"
release = bri.__version__
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_nb",  # Markdown (MyST) pages and notebooks
    "sphinx_click",  # the command reference, from bri.cli
    "sphinx_copybutton",
    "sphinx_design",  # cards and grids
]

templates_path = ["_templates"]
exclude_patterns = ["**.ipynb_checkpoints"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "biotite": ("https://www.biotite-python.org/latest/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    # 'numba':    ('https://numba.pydata.org/numba-doc/latest/', None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    # 'tqdm':     ('https://tqdm.github.io/', None),
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# sphinx-book-theme builds on pydata-sphinx-theme. To switch to the latter,
# set html_theme = "pydata_sphinx_theme" and replace the options below that
# only the book theme has (repository_url, repository_branch, path_to_docs,
# use_repository_button, use_issues_button, home_page_in_toc) with PyData's
# icon_links and use_edit_page_button.
html_theme = "sphinx_book_theme"
html_title = "Backbone Rigid Invariant"
html_theme_options = {
    "repository_url": "https://github.com/AAAAAkki/Backbone_invariant-public_release",
    "repository_branch": "main",
    "path_to_docs": "docs/source",
    "use_repository_button": True,
    "use_issues_button": True,
    "home_page_in_toc": True,
    "show_toc_level": 2,
    "icon_links": [
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/backbone-rigid-invariant/",
            "icon": "fa-brands fa-python",
        },
    ],
}

# -- Options for autodoc and autosummary --------------------------------------
autoclass_content = "both"
autodoc_member_order = "bysource"
# The module pages list their functions and classes in autosummary tables;
# each gets a page of its own in generated/ (see _templates/autosummary).
autosummary_generate = True
# In the "On this page" sidebar, name members without their module.
toc_object_entries_show_parents = "hide"

# -- Options for MyST and myst-nb -------------------------------------------
# https://myst-nb.readthedocs.io/en/latest/configuration.html

myst_enable_extensions = ["colon_fence"]
# Keep Markdown links as written: the notebooks' tables of contents link to
# the <a id="..."> anchors of their headings. Pages link to each other with
# {doc}, not with Markdown links.
myst_all_links_external = True
# Run the notebooks when the docs are built, so that their outputs match this
# version of bri; a notebook that fails stops the build. Locally, a notebook
# runs again only after it changes.
nb_execution_mode = "cache"
nb_execution_timeout = 600
nb_execution_raise_on_error = True
nb_execution_show_tb = True  # the traceback of a failing cell, in the log

# -- Options for sphinx-copybutton -------------------------------------------
# Copy commands and code without their shell and Python prompts.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True


# -- The tutorials -----------------------------------------------------------


def _copy_notebook(source: Path, target: Path) -> None:
    """Copy a notebook, hiding the output of its ``!pip install`` cells.

    The docs build installs what the notebooks need, so pip would only report
    that it is there. The copy is written only when it changes, so that
    Sphinx does not read it again.
    """
    notebook = json.loads(source.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        lines = cell["source"]
        if isinstance(lines, str):
            lines = lines.splitlines()
        if cell["cell_type"] == "code" and any(
            line.lstrip().startswith("!pip install") for line in lines
        ):
            tags = cell.setdefault("metadata", {}).setdefault("tags", [])
            if "remove-output" not in tags:
                tags.append("remove-output")
    text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        _ = target.write_text(text, encoding="utf-8")


def _copy_tutorials(app: Sphinx) -> None:
    """Copy the example notebooks, and the data they read, into tutorials/.

    Sphinx reads only the files under docs/source, and the notebooks run in
    their folder, so that their relative paths work. examples/ stays their
    source; git ignores the copies.
    """
    examples = ROOT / "examples"
    tutorials = DOCS / "tutorials"
    tutorials.mkdir(exist_ok=True)
    for notebook in sorted(examples.glob("examples-part*.ipynb")):
        _copy_notebook(notebook, tutorials / notebook.name)
    _ = shutil.copytree(
        examples / "example_data" / "predictions",
        tutorials / "example_data" / "predictions",
        dirs_exist_ok=True,
    )


def setup(app: Sphinx) -> None:
    _ = app.connect("builder-inited", _copy_tutorials)

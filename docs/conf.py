project = "SAGEflex"
copyright = "2026 University of Oxford"
author = "Yihong Zhou, Dylan Cope, Hongtai Zeng, James Briant, Abhishek Dasgupta, Thomas Morstyn"
release = "0.1.0"

extensions = [
    "autoapi.extension",
    "myst_nb",
    "sphinxcontrib.mermaid",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = ["_build", "**.ipynb_checkpoints"]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]

html_theme_options = {
    "github_url": "https://github.com/PSALOxford/SAGEflex",
    "navigation_with_keys": False,
}

# sphinx-autoapi: generate API docs from source without importing the package
autoapi_dirs = ["../src"]
autoapi_type = "python"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_own_page_level = "module"
autoapi_ignore = [
    "*/src/test.py",  # top-level script, not public API
    "*/src/train.py",  # top-level script, not public API
    "*/networks/*",  # internal power-flow implementation with cross-package relative imports
    "*/envs/powerflow/*",  # wraps networks with deep relative imports autoapi can't resolve
]

# myst-nb: notebooks already have output, skip re-execution
nb_execution_mode = "off"

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "jax": ("https://jax.readthedocs.io/en/latest/", None),
}

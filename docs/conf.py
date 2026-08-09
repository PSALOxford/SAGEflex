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
html_css_files = ["sageflex.css"]
html_favicon = "_static/brand/sageflex-favicon.png"

html_theme_options = {
    "github_url": "https://github.com/PSALOxford/SAGEflex",
    "navigation_with_keys": False,
    "logo": {
        "image_light": "_static/brand/sageflex-logo-light-hd.png",
        "image_dark": "_static/brand/sageflex-logo-dark-hd.png",
        "alt_text": "SAGEflex",
    },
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
    "*/sageflex/networks/*",  # legacy numerical kernels, not envs/networks API
]

# myst-nb: notebooks already have output, skip re-execution
nb_execution_mode = "off"

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]

# Keep mathematical documentation reproducible and available offline.  The SVG
# component contains the TeX input processor, renderer, and default font paths.
mathjax_path = "vendor/mathjax/tex-svg.js"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "jax": ("https://jax.readthedocs.io/en/latest/", None),
}

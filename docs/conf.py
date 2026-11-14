project = "SAGEflex"
copyright = "2026 University of Oxford"
author = "Yihong Zhou, Dylan Cope, Hongtai Zeng, James Briant, Abhishek Dasgupta, Thomas Morstyn"
release = "0.1.0"

extensions = [
    "myst_nb",
    "sphinxcontrib.mermaid",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = [
    "_build", "**.ipynb_checkpoints", "_static/**/*.md",
    # Keep maintenance history in Git, outside the public documentation site.
    "architecture-roadmap.md", "architecture/adr/**",
]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["sageflex.css"]
html_favicon = "_static/brand/sageflex-favicon.png"

html_theme_options = {
    "github_url": "https://github.com/PSALOxford/SAGEflex",
    "navigation_with_keys": False,
    "logo": {
        "image_light": "_static/brand/sageflex-logo-light.svg",
        "image_dark": "_static/brand/sageflex-logo-dark.svg",
        "alt_text": "SAGEflex",
    },
}

# CI executes every notebook with nbmake. The website renders only curated,
# source-controlled results so local paths and compiler logs are not published.
nb_execution_mode = "off"

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]
myst_heading_anchors = 3
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
viewcode_follow_imported_members = False
autosummary_generate = False

# Keep mathematical documentation reproducible and available offline.  The SVG
# component contains the TeX input processor, renderer, and default font paths.
mathjax_path = "vendor/mathjax/tex-svg.js"

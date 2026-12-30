from html import escape
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from docutils import nodes
from markupsafe import Markup
from sphinx.util.osutil import relative_uri


project = "SAGEflex"
author = (
    "Yihong Zhou, Dylan Cope, Hongtai Zeng, Abhishek Dasgupta, "
    "James Briant, Jakob Foerster and Thomas Morstyn"
)
copyright = f"2026 {author}"
release = "1.0.0"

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
    # Tutorial 1 can create local profiles and a separate HEDGE checkout.
    "tutorials/data/**", "tutorials/hedge/**",
    "releasing.md",
]

html_theme = "pydata_sphinx_theme"
html_context = {
    "default_mode": "light",
    "copyright": Markup.escape(copyright).replace(
        "Yihong Zhou", Markup('<a href="https://yihong-zhou.github.io/">Yihong Zhou</a>')
    ),
}
html_static_path = ["_static"]
html_css_files = ["sageflex.css"]
html_favicon = "_static/brand/sageflex-favicon.png"
html_logo = "_static/brand/sageflex-logo-light.svg"

html_sidebars = {"**": ["sidebar-nav-bs"]}

html_theme_options = {
    "github_url": "https://github.com/PSALOxford/SAGEflex",
    "secondary_sidebar_items": ["page-toc"],
    "show_nav_level": 1,
    "header_links_before_dropdown": 7,
    "navigation_with_keys": False,
    "navbar_persistent": ["search-button-field"],
    "navbar_end": ["navbar-icon-links"],
    "logo": {"alt_text": "SAGEflex"},
}

# The website renders only the notebook outputs saved in the repository.
nb_execution_mode = "off"

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]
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


def add_installation_selector(app, pagename, templatename, context, doctree):
    """Let Sphinx resolve the script path for both HTML builders."""
    if pagename == "installation":
        app.add_js_file("installation.js", defer="defer")


def build_downloads(app, exception):
    """Keep notebook bytes intact and omit home directories from hosted records."""
    if exception is not None or app.builder.format != "html":
        return
    downloads = Path(app.outdir) / "_downloads"
    for record in downloads.glob("*/*.json"):
        original = record.read_text(encoding="utf-8")
        public = re.sub(r'/home/[^/"\s]+/', '~/', original)
        if public != original:
            record.write_text(public, encoding="utf-8")
    target = downloads / "tutorials"
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(target / "sageflex-tutorials.zip", "w", ZIP_DEFLATED) as archive:
        for notebook in sorted((Path(app.srcdir) / "tutorials").glob("[0-9]*.ipynb")):
            shutil.copyfile(notebook, target / notebook.name)
            archive.write(notebook, notebook.name)


def add_tutorial_downloads(app, doctree, docname):
    """Place native download links below the page title in HTML and dirhtml."""
    if app.builder.format != "html" or not docname.startswith("tutorials/"):
        return
    page = app.builder.get_target_uri(docname)
    directory = relative_uri(page, "_downloads/tutorials/")
    all_notebooks = f'<a download href="{directory}sageflex-tutorials.zip">Download all notebooks (.zip)</a>'
    colab = "https://colab.research.google.com/github/PSALOxford/SAGEflex/blob/main/docs/tutorials/"
    if docname == "tutorials/index":
        links = []
        for notebook in sorted((Path(app.srcdir) / "tutorials").glob("[0-9]*.ipynb")):
            title = app.env.titles[f"tutorials/{notebook.stem}"].astext()
            links.append(
                f'<li><a download href="{directory}{notebook.name}">{escape(title)}</a>'
                f' · <a href="{colab}{notebook.name}">Open in Colab</a></li>'
            )
        actions = (
            f"<p>{all_notebooks}</p>"
            "<details><summary>Open or download a notebook (.ipynb)</summary>"
            f"<ul>{''.join(links)}</ul></details>"
        )
    elif Path(app.env.doc2path(docname)).suffix == ".ipynb":
        filename = Path(docname).name + ".ipynb"
        actions = (
            f'<p><a href="{colab}{filename}">Open in Colab</a>'
            f' <a download href="{directory}{filename}">Download notebook (.ipynb)</a>'
            f" {all_notebooks}</p>"
        )
    else:
        return
    html = f'<div class="sf-actions sf-downloads d-print-none">{actions}</div>'
    section = next(doctree.findall(nodes.section))
    section.insert(1, nodes.raw("", html, format="html"))


def setup(app):
    # PyData restores a saved mode before applying the site default.
    app.add_js_file(
        None,
        body='document.documentElement.dataset.mode = document.documentElement.dataset.theme = "light";',
        priority=100,
    )
    app.connect("html-page-context", add_installation_selector)
    app.connect("doctree-resolved", add_tutorial_downloads)
    app.connect("build-finished", build_downloads)

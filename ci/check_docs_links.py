"""Check generated documentation links without requiring network access."""

from __future__ import annotations

import argparse
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


class _DocumentLinks(HTMLParser):
    """Collect local link targets and HTML anchors from one generated page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []
        self.anchors: set[str] = set()

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attributes = dict(attrs)
        anchor = attributes.get("id")
        if anchor:
            self.anchors.add(anchor)
        for attribute in ("href", "src"):
            target = attributes.get(attribute)
            if target:
                self.targets.append(target)


@lru_cache(maxsize=None)
def _parse_html(path: Path) -> _DocumentLinks:
    page = _DocumentLinks()
    page.feed(path.read_text(encoding="utf-8"))
    return page


def _resolve_target(site_root: Path, page: Path, target: str) -> tuple[Path, str]:
    parsed = urlsplit(target)
    target_path = unquote(parsed.path)
    if target_path.startswith("/"):
        resolved = site_root / target_path.lstrip("/")
    elif target_path:
        resolved = page.parent / target_path
    else:
        resolved = page
    if resolved.is_dir():
        resolved = resolved / "index.html"
    return resolved.resolve(), unquote(parsed.fragment)


def check_site(site_root: Path) -> list[str]:
    """Return human-readable failures for local links in generated HTML."""
    root = site_root.resolve()
    failures: list[str] = []
    pages = [
        page
        for page in sorted(root.rglob("*.html"))
        if "_static" not in page.relative_to(root).parts
    ]
    if not pages:
        return [f"no generated HTML pages found below {root}"]

    for page in pages:
        for target in _parse_html(page).targets:
            parsed = urlsplit(target)
            if (
                parsed.scheme
                or parsed.netloc
                or target.startswith(("mailto:", "data:"))
            ):
                continue
            resolved, fragment = _resolve_target(root, page, target)
            try:
                resolved.relative_to(root)
            except ValueError:
                failures.append(
                    f"{page.relative_to(root)}: link escapes site: {target}"
                )
                continue
            if not resolved.exists():
                failures.append(f"{page.relative_to(root)}: missing target: {target}")
                continue
            if fragment and resolved.suffix == ".html":
                if fragment not in _parse_html(resolved).anchors:
                    failures.append(
                        f"{page.relative_to(root)}: missing anchor in {target}"
                    )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check local links and anchors in generated Sphinx HTML."
    )
    parser.add_argument("site_root", type=Path)
    args = parser.parse_args()
    failures = check_site(args.site_root)
    notebooks = sorted((Path(__file__).resolve().parents[1] / "docs/tutorials").glob("[0-9]*.ipynb"))
    downloads = args.site_root / "_downloads/tutorials"
    with ZipFile(downloads / "sageflex-tutorials.zip") as archive:
        if archive.namelist() != [source.name for source in notebooks]:
            failures.append("The tutorial ZIP must contain exactly the standalone notebooks.")
        for source in notebooks:
            content = source.read_bytes()
            if archive.read(source.name) != content or (downloads / source.name).read_bytes() != content:
                failures.append(f"Outdated tutorial download for {source.name}.")
    if failures:
        raise SystemExit(
            "Generated documentation link check failed:\n"
            + "\n".join(failures)
        )
    page_count = sum(
        1
        for page in args.site_root.rglob("*.html")
        if "_static" not in page.relative_to(args.site_root).parts
    )
    print(f"Generated documentation links: PASSED ({page_count} HTML pages)")


if __name__ == "__main__":
    main()

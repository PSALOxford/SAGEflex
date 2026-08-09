# SAGEflex brand assets

The base PNG assets are exact crops of the SAGEflex brand board supplied by the
project owner. The `-hd` variants are deterministic 3x Lanczos resizes; the
`-4x` variants increase each HD dimension by another factor of four for
high-density displays. They do not redraw the wordmark or change its palette.
The light logo preserves the original navy/cyan/green/violet palette. The dark
logo is the board's monochrome mark rendered in white so the same geometry
remains legible on dark surfaces.

Use the horizontal logos for page branding, `sageflex-icon.png` for larger
standalone marks, and `sageflex-favicon.png` for browser metadata. Do not
redraw or generatively recreate the wordmark when resizing is sufficient.
`sageflex-grid-animation.svg` is the self-contained, reduced-motion-aware
counterpart of the documentation homepage animation used in the repository
README.

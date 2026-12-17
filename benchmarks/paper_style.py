"""Shared typesetting for this paper; not a SAGEflex plotting default."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

for font_path in (Path.home() / ".local/share/fonts/sageflex-times-new-roman").glob(
    "*.TTF"
):
    font_manager.fontManager.addfont(font_path)
font_manager.findfont(
    font_manager.FontProperties(family="Times New Roman"), fallback_to_default=False
)

STYLE = {
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "lines.linewidth": 1.2,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.cal": "Times New Roman:italic",
    "mathtext.sf": "Times New Roman",
    "mathtext.tt": "Times New Roman",
    "mathtext.fallback": None,
}


def save_figure(figure, output, name):
    with plt.rc_context(STYLE):
        for extension in ("pdf", "png"):
            figure.savefig(
                Path(output) / f"{name}.{extension}",
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.025,
            )


def single_column(figure, height_pt):
    """Set the final ICML column size and use physical points for all labels."""
    from matplotlib.text import Text

    figure.set_layout_engine("none")
    figure.set_size_inches(3.25, height_pt / 72)
    for axis in figure.axes:
        axis.tick_params(which="major", labelsize=7.6, length=2, pad=1.5, width=0.5)
        axis.tick_params(which="minor", length=1, width=0.4)
        for spine in axis.spines.values():
            spine.set_linewidth(0.55)
        axis.xaxis.labelpad = axis.yaxis.labelpad = 1
    for label in figure.findobj(Text):
        label.set_fontsize(7.6)


def place_panel(axis, left, top, width, height):
    """Position a panel in points measured from the top left of the figure."""
    w, h = axis.figure.get_size_inches() * 72
    axis.set_position([left / w, 1 - (top + height) / h, width / w, height / h])


def save_column(figure, output, name):
    """Keep the canvas width fixed so LaTeX preserves the label size."""
    output.mkdir(exist_ok=True, parents=True)
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=360, bbox_inches=None)
    plt.close(figure)


def compact_ticks(value, position):
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"

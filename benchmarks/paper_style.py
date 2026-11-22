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

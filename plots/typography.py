"""Common figure typography and panel lettering.
Sizes are in points at a reference width of 7.25 inches; larger
case-study canvases scale proportionally for comparable print lettering.
"""
import string
import matplotlib.pyplot as plt
from .font import manuscript_font

def configure_typography(width=7.25):
    scale = width / 7.25
    plt.rcParams.update({
        "font.family": manuscript_font(),
        "mathtext.fontset": "cm",
        "font.size": 9 * scale,
        "axes.labelsize": 9.5 * scale,
        "axes.titlesize": 9.5 * scale,
        "xtick.labelsize": 8.5 * scale,
        "ytick.labelsize": 8.5 * scale,
        "legend.fontsize": 9 * scale,
        "figure.labelsize": 9.5 * scale,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    })

def label_panels(axes):
    """Upper-left capital letters, in reading order; no single-panel labels."""
    axes = list(axes.flat)
    if len(axes) < 2:
        return
    for letter, ax in zip(string.ascii_uppercase, axes):
        ax.text(0, 1.025, letter, transform=ax.transAxes,
                ha="left", va="bottom", fontweight="bold",
                fontsize=10.5 * ax.figure.get_figwidth() / 7.25,
                clip_on=False, gid=f"panel-{letter}")

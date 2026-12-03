from pathlib import Path

import matplotlib.pyplot as plt

PLOT_STYLE_PATH = Path(__file__).resolve().parent / "plot_style.mplstyle"

def use_plot_style() -> None:
    plt.style.use(str(PLOT_STYLE_PATH))

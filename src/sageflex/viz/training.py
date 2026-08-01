"""Plot training curves from algorithm-agnostic metric histories."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(
    history: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """Save cost, constraint, dual, and PPO metric histories."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vio_keys = sorted(k for k in history if k.startswith("vio_"))
    lam_keys = sorted(k for k in history if k.startswith("lam_"))

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    color_count = max(len(vio_keys), len(lam_keys), 1)
    cmap = plt.cm.tab10(np.linspace(0, 1, color_count))

    ax1 = axes[0]
    ax1.plot(history["cost"], label="Economic Cost", color="blue")
    ax1.set_ylabel("Cost")
    ax1.legend(loc="upper left")
    ax1b = ax1.twinx()
    if vio_keys:
        for key, color in zip(vio_keys, cmap):
            ax1b.plot(
                history[key],
                label=key.removeprefix("vio_"),
                linestyle="--",
                alpha=0.7,
                color=color,
            )
        ax1b.set_ylabel("Violation Magnitude")
        ax1b.legend(loc="upper right")
        ax1.set_title("Primal Metrics")
    else:
        ax1b.set_yticks([])
        ax1.set_title("Training Cost")

    ax2 = axes[1]
    if lam_keys:
        for key, color in zip(lam_keys, cmap):
            ax2.plot(history[key], label=key.removeprefix("lam_"), color=color)
        ax2.set_ylabel("Dual Value")
        ax2.set_title("Dual Variables")
        ax2.legend()
    else:
        if "ratio" in history:
            ax2.plot(history["ratio"], label="Policy Ratio", color="purple")
            ax2.legend()
        ax2.set_ylabel("Ratio")
        ax2.set_title("Policy Stability")

    ax3 = axes[2]
    ax3.plot(history["actor_loss"], label="Actor Loss", color="blue")
    ax3.plot(history["critic_loss"], label="Critic Loss", color="red")
    ax3b = ax3.twinx()
    ax3b.plot(history["entropy"], label="Entropy", color="green", linestyle="--")
    ax3.set_ylabel("Loss")
    ax3b.set_ylabel("Entropy")
    ax3.set_title("PPO Losses")
    ax3.legend(loc="upper left")
    ax3b.legend(loc="upper right")
    ax3.set_xlabel("Primal Step")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Training curves saved to {output_path}")

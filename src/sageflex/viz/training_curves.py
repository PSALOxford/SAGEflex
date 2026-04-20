"""Plot training curves from history dict returned by MARLTrainer.train()."""

import os
import matplotlib.pyplot as plt


def plot_training_curves(history: dict, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    ax1 = axes[0]
    ax1.plot(history["cost"], label="Economic Cost", color="blue")
    ax1.set_ylabel("Cost")
    ax1.legend(loc="upper left")
    ax1b = ax1.twinx()
    ax1b.plot(history["v_vio"], label="Voltage Vio", color="red", linestyle="--", alpha=0.7)
    ax1b.plot(history["bat_vio"], label="Battery Vio", color="orange", linestyle="--", alpha=0.7)
    ax1b.plot(history["hp_vio"], label="HP Temp Vio", color="green", linestyle="--", alpha=0.7)
    ax1b.plot(history["gen_vio"], label="Gen Ramp Vio", color="purple", linestyle="--", alpha=0.7)
    ax1b.set_ylabel("Violation Magnitude")
    ax1b.legend(loc="upper right")
    ax1.set_title("Primal Metrics")

    ax2 = axes[1]
    ax2.plot(history["lam_v"], label="λ Voltage", color="red")
    ax2.plot(history["lam_bat_t"], label="λ Battery Step", color="orange")
    ax2.plot(history["lam_bat_e"], label="λ Battery End", color="brown")
    ax2.plot(history["lam_hp_t"], label="λ HP Step", color="green")
    ax2.plot(history["lam_hp_e"], label="λ HP End", color="olive")
    ax2.plot(history["lam_gen"], label="λ Gen", color="purple")
    ax2.set_ylabel("Dual Value")
    ax2.set_title("Dual Variables")
    ax2.legend()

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
    plt.savefig(save_path)
    plt.close()
    print(f"Training curves saved to {save_path}")

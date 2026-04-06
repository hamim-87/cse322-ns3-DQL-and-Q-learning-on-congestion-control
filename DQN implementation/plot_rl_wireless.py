
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.join(HERE, "results_wireless_rl")
BASELINE_DIR = os.path.join(HERE, "results_wireless")

SWEEPS = [
    ("nNodes", "Number of Nodes"),
    ("nFlows", "Number of Flows"),
    ("packetsPerSec", "Packets per Second"),
    ("speed", "Node Speed (m/s)"),
]

METRICS = [
    ("throughput_kbps", "Throughput (Kbps)"),
    ("delay_s", "Delay (s)"),
    ("pdr_pct", "PDR (%)"),
    ("drop_ratio_pct", "Drop Ratio (%)"),
    ("energy_j", "Energy (J)"),
]


def load_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return list(csv.DictReader(f))


def plot_learning_curve():
    path = os.path.join(RL_DIR, "learning_curve.csv")
    rows = load_csv(path)
    if not rows:
        print(f"  (no learning curve at {path})")
        return
    ep = [int(r["episode"]) for r in rows]
    reward = [float(r["reward"]) for r in rows]
    thr = [float(r["thr_kbps"]) for r in rows]
    eps = [float(r.get("epsilon", 0.0)) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ep, reward, color="#2196F3", linewidth=1.8)
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Episode reward")
    axes[0].set_title("DQN learning curve — reward")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, thr, color="#4CAF50", linewidth=1.8)
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Final throughput (Kbps)")
    axes[1].set_title("DQN learning curve — throughput")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(ep, eps, color="#FF9800", linewidth=1.8)
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Epsilon")
    axes[2].set_title("Exploration schedule")
    axes[2].grid(True, alpha=0.3)

    out = os.path.join(RL_DIR, "learning_curve.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {out}")


def plot_sweep_compare(sweep_key, sweep_label):
    rl_path = os.path.join(RL_DIR, f"vary_{sweep_key}.csv")
    base_path = os.path.join(BASELINE_DIR, f"vary_{sweep_key}.csv")
    rl_rows = load_csv(rl_path)
    base_rows = load_csv(base_path)
    if not rl_rows:
        print(f"  (no RL sweep at {rl_path})")
        return
    if not base_rows:
        print(f"  (no baseline sweep at {base_path})")
        return

    # Assume matching x values in the same order.
    x_vals = [float(r[sweep_key]) for r in rl_rows]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()

    for idx, (m_key, m_label) in enumerate(METRICS):
        ax = axes_flat[idx]
        base_y = [float(r.get(m_key, 0) or 0) for r in base_rows]
        rl_y = [float(r.get(m_key, 0) or 0) for r in rl_rows]
        # Truncate to common length.
        n = min(len(base_y), len(rl_y), len(x_vals))
        xs = np.arange(n)
        width = 0.38
        ax.bar(xs - width / 2, base_y[:n], width, label="Baseline (fixed)",
               color="#90A4AE", edgecolor="#455A64")
        ax.bar(xs + width / 2, rl_y[:n], width, label="DQN",
               color="#2196F3", edgecolor="#0D47A1")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(v)) if v.is_integer() else f"{v:g}"
                            for v in x_vals[:n]])
        ax.set_xlabel(sweep_label)
        ax.set_ylabel(m_label)
        ax.set_title(m_label)
        ax.grid(True, alpha=0.3, axis="y")
        if idx == 0:
            ax.legend(loc="best")

    axes_flat[5].set_visible(False)
    fig.suptitle(f"Baseline vs DQN — varying {sweep_label}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(RL_DIR, f"vary_{sweep_key}_compare.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {out}")


def plot_throughput_summary():
    """One summary figure: RL vs baseline average throughput per sweep."""
    base_means = []
    rl_means = []
    labels = []
    for key, label in SWEEPS:
        br = load_csv(os.path.join(BASELINE_DIR, f"vary_{key}.csv"))
        rr = load_csv(os.path.join(RL_DIR, f"vary_{key}.csv"))
        if not br or not rr:
            continue
        bthr = np.mean([float(r.get("throughput_kbps", 0) or 0) for r in br])
        rthr = np.mean([float(r.get("throughput_kbps", 0) or 0) for r in rr])
        base_means.append(bthr)
        rl_means.append(rthr)
        labels.append(label)

    if not labels:
        return
    xs = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(xs - width / 2, base_means, width, label="Baseline",
           color="#90A4AE", edgecolor="#455A64")
    ax.bar(xs + width / 2, rl_means, width, label="DQN",
           color="#2196F3", edgecolor="#0D47A1")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylabel("Mean throughput (Kbps)")
    ax.set_title("DQN vs baseline — mean throughput per parameter sweep")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    for i, (b, r) in enumerate(zip(base_means, rl_means)):
        ax.text(i - width / 2, b, f"{b:.0f}", ha="center", va="bottom",
                fontsize=9)
        ax.text(i + width / 2, r, f"{r:.0f}", ha="center", va="bottom",
                fontsize=9)
    plt.tight_layout()
    out = os.path.join(RL_DIR, "throughput_summary.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {out}")


def main():
    os.makedirs(RL_DIR, exist_ok=True)
    print("=== DQN wireless RL plots ===")
    plot_learning_curve()
    for key, label in SWEEPS:
        plot_sweep_compare(key, label)
    plot_throughput_summary()
    print("Done.")


if __name__ == "__main__":
    main()

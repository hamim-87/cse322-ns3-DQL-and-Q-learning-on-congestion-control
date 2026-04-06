#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate plots from wireless 802.11 mobile ad-hoc network experiments.

Produces 20 plots (5 metrics x 4 parameters):
  Metrics:    Throughput, Delay, PDR, Drop Ratio, Energy
  Parameters: Nodes, Flows, Packets/sec, Speed
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import csv

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_wireless")

# Parameter sweep definitions
SWEEPS = {
    "nNodes": {
        "label": "Number of Nodes",
        "file": "vary_nNodes.csv",
        "key": "nNodes",
    },
    "nFlows": {
        "label": "Number of Flows",
        "file": "vary_nFlows.csv",
        "key": "nFlows",
    },
    "packetsPerSec": {
        "label": "Packets per Second",
        "file": "vary_packetsPerSec.csv",
        "key": "packetsPerSec",
    },
    "speed": {
        "label": "Node Speed (m/s)",
        "file": "vary_speed.csv",
        "key": "speed",
    },
}

# Metric definitions
METRICS = {
    "throughput_kbps": {
        "label": "Network Throughput (Kbps)",
        "title": "Network Throughput",
        "color": "#2196F3",
        "marker": "o",
    },
    "delay_s": {
        "label": "End-to-End Delay (s)",
        "title": "End-to-End Average Delay",
        "color": "#FF9800",
        "marker": "s",
    },
    "pdr_pct": {
        "label": "Packet Delivery Ratio (%)",
        "title": "Packet Delivery Ratio",
        "color": "#4CAF50",
        "marker": "^",
    },
    "drop_ratio_pct": {
        "label": "Packet Drop Ratio (%)",
        "title": "Packet Drop Ratio",
        "color": "#F44336",
        "marker": "D",
    },
    "energy_j": {
        "label": "Total Energy Consumption (J)",
        "title": "Energy Consumption",
        "color": "#9C27B0",
        "marker": "v",
    },
}


def load_csv(filepath):
    """Load CSV file and return list of dicts."""
    if not os.path.exists(filepath):
        print(f"  WARNING: {filepath} not found, skipping.")
        return None
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        return list(reader)


def plot_metric_vs_param(sweep_name, sweep_info, metric_name, metric_info, data):
    """Create a single plot: metric vs parameter."""
    x_key = sweep_info["key"]
    x_vals = [float(row[x_key]) for row in data]
    y_vals = [float(row[metric_name]) for row in data]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x_vals, y_vals,
            color=metric_info["color"],
            marker=metric_info["marker"],
            linewidth=2,
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=2,
            markeredgecolor=metric_info["color"])

    # Fill area under line
    ax.fill_between(x_vals, y_vals, alpha=0.1, color=metric_info["color"])

    ax.set_xlabel(sweep_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")
    ax.set_title(f'{metric_info["title"]} vs {sweep_info["label"]}',
                 fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xticks(x_vals)

    # Add value labels
    for x, y in zip(x_vals, y_vals):
        ax.annotate(f'{y:.2f}', (x, y),
                    textcoords="offset points", xytext=(0, 12),
                    ha='center', fontsize=9, fontweight='bold',
                    color=metric_info["color"])

    plt.tight_layout()

    filename = f"{metric_name}_vs_{sweep_name}.png"
    filepath = os.path.join(RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filename


def plot_combined_metrics(sweep_name, sweep_info, data):
    """Create a combined 2x3 subplot for all metrics of one parameter sweep."""
    x_key = sweep_info["key"]
    x_vals = [float(row[x_key]) for row in data]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes_flat = axes.flatten()

    metric_names = list(METRICS.keys())

    for idx, metric_name in enumerate(metric_names):
        ax = axes_flat[idx]
        mi = METRICS[metric_name]
        y_vals = [float(row[metric_name]) for row in data]

        ax.plot(x_vals, y_vals,
                color=mi["color"], marker=mi["marker"],
                linewidth=2, markersize=8,
                markerfacecolor="white", markeredgewidth=2,
                markeredgecolor=mi["color"])
        ax.fill_between(x_vals, y_vals, alpha=0.1, color=mi["color"])
        ax.set_xlabel(sweep_info["label"], fontsize=10)
        ax.set_ylabel(mi["label"], fontsize=10)
        ax.set_title(mi["title"], fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xticks(x_vals)

        for x, y in zip(x_vals, y_vals):
            ax.annotate(f'{y:.1f}', (x, y),
                        textcoords="offset points", xytext=(0, 10),
                        ha='center', fontsize=8, color=mi["color"])

    # Hide unused subplot
    axes_flat[5].set_visible(False)

    fig.suptitle(f'Wireless 802.11 MANET - Varying {sweep_info["label"]}',
                 fontsize=15, fontweight="bold")
    plt.tight_layout()

    filename = f"combined_{sweep_name}.png"
    filepath = os.path.join(RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filename


def main():
    print("=== Generating Wireless 802.11 MANET Plots ===\n")

    if not os.path.exists(RESULTS_DIR):
        print(f"ERROR: Results directory not found: {RESULTS_DIR}")
        print("Run 'python3 run_wireless.py' first.")
        return

    total_plots = 0

    for sweep_name, sweep_info in SWEEPS.items():
        filepath = os.path.join(RESULTS_DIR, sweep_info["file"])
        data = load_csv(filepath)

        if data is None or len(data) == 0:
            print(f"  No data for {sweep_name}, skipping.")
            continue

        print(f"--- Varying {sweep_info['label']} ---")

        # Individual plots
        for metric_name, metric_info in METRICS.items():
            fname = plot_metric_vs_param(sweep_name, sweep_info,
                                         metric_name, metric_info, data)
            print(f"  Saved: {fname}")
            total_plots += 1

        # Combined plot
        fname = plot_combined_metrics(sweep_name, sweep_info, data)
        print(f"  Saved: {fname} (combined)")
        total_plots += 1

    print(f"\n=== Generated {total_plots} plots in: {RESULTS_DIR} ===")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run wireless 802.11 mobile ad-hoc network experiments.

Parameter sweeps:
  1. Vary number of nodes:       20, 40, 60, 80, 100
  2. Vary number of flows:       10, 20, 30, 40, 50
  3. Vary packets per second:    100, 200, 300, 400, 500
  4. Vary node speed (m/s):      5, 10, 15, 20, 25

Metrics collected: Throughput, Delay, PDR, Drop Ratio, Energy

Usage:
    python3 run_wireless.py           # Run all experiments
    python3 run_wireless.py --nodes   # Only vary nodes
    python3 run_wireless.py --flows   # Only vary flows
    python3 run_wireless.py --pps     # Only vary packets/sec
    python3 run_wireless.py --speed   # Only vary speed
"""

import subprocess
import os
import sys
import csv
import argparse

# --- Parameter values ---
NODE_VALUES = [20, 40, 60, 80, 100]
FLOW_VALUES = [10, 20, 30, 40, 50]
PPS_VALUES = [100, 200, 300, 400, 500]
SPEED_VALUES = [5, 10, 15, 20, 25]

# --- Defaults (used when not varying that parameter) ---
DEFAULT_NODES = 20
DEFAULT_FLOWS = 10
DEFAULT_PPS = 100
DEFAULT_SPEED = 5
DEFAULT_AREA = 500      # meters
DEFAULT_SIMTIME = 50    # seconds
DEFAULT_PACKETSIZE = 1024

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_wireless")
METRICS = ["throughput_kbps", "delay_s", "pdr_pct", "drop_ratio_pct", "energy_j"]


def find_ns3_path():
    """Find ns3 executable by walking up from current directory."""
    curr = os.path.dirname(os.path.abspath(__file__))
    while True:
        ns3 = os.path.join(curr, "ns3")
        if os.path.isfile(ns3):
            return ns3
        parent = os.path.dirname(curr)
        if parent == curr:
            print("ERROR: Could not find 'ns3' executable.")
            sys.exit(1)
        curr = parent


def run_single(ns3_path, nNodes, nFlows, pps, speed, seed=1):
    """Run a single simulation and return metrics dict."""
    ns3_dir = os.path.dirname(ns3_path)

    sim_args = (
        f"scratch/wireless-sim"
        f" --nNodes={nNodes}"
        f" --nFlows={nFlows}"
        f" --packetsPerSec={pps}"
        f" --speed={speed}"
        f" --packetSize={DEFAULT_PACKETSIZE}"
        f" --simTime={DEFAULT_SIMTIME}"
        f" --areaSize={DEFAULT_AREA}"
        f" --seed={seed}"
    )

    cmd = f'{ns3_path} run "{sim_args}"'
    result = subprocess.run(cmd, shell=True, cwd=ns3_dir,
                            capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        print(f"    ERROR: {result.stderr[-300:] if result.stderr else 'unknown'}")
        return None

    # Parse CSV output: throughput,delay,pdr,dropRatio,energy
    line = result.stdout.strip()
    if not line:
        print("    ERROR: No output from simulation")
        return None

    parts = line.split(",")
    if len(parts) != 5:
        print(f"    ERROR: Unexpected output: {line}")
        return None

    return {
        "throughput_kbps": float(parts[0]),
        "delay_s": float(parts[1]),
        "pdr_pct": float(parts[2]),
        "drop_ratio_pct": float(parts[3]),
        "energy_j": float(parts[4]),
    }


def run_sweep(ns3_path, param_name, param_values, get_args):
    """Run a parameter sweep and save results to CSV."""
    csv_path = os.path.join(RESULTS_DIR, f"vary_{param_name}.csv")
    print(f"\n=== Varying {param_name}: {param_values} ===")

    rows = []
    for val in param_values:
        args = get_args(val)
        print(f"  {param_name}={val} -> nNodes={args[0]}, nFlows={args[1]}, "
              f"pps={args[2]}, speed={args[3]}")

        metrics = run_single(ns3_path, *args)
        if metrics:
            row = {param_name: val}
            row.update(metrics)
            rows.append(row)
            print(f"    throughput={metrics['throughput_kbps']:.2f} Kbps, "
                  f"delay={metrics['delay_s']*1000:.2f} ms, "
                  f"PDR={metrics['pdr_pct']:.2f}%, "
                  f"drop={metrics['drop_ratio_pct']:.2f}%, "
                  f"energy={metrics['energy_j']:.2f} J")
        else:
            print(f"    FAILED - skipping")

    # Save CSV
    if rows:
        fieldnames = [param_name] + METRICS
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Saved: {csv_path}")

    return rows


def main():
    parser = argparse.ArgumentParser(description="Run wireless 802.11 experiments")
    parser.add_argument("--nodes", action="store_true", help="Vary number of nodes")
    parser.add_argument("--flows", action="store_true", help="Vary number of flows")
    parser.add_argument("--pps", action="store_true", help="Vary packets per second")
    parser.add_argument("--speed", action="store_true", help="Vary node speed")
    args = parser.parse_args()

    run_all = not (args.nodes or args.flows or args.pps or args.speed)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ns3_path = find_ns3_path()
    print(f"Found ns3 at: {ns3_path}")

    if run_all or args.nodes:
        run_sweep(ns3_path, "nNodes", NODE_VALUES,
                  lambda v: (v, DEFAULT_FLOWS, DEFAULT_PPS, DEFAULT_SPEED))

    if run_all or args.flows:
        run_sweep(ns3_path, "nFlows", FLOW_VALUES,
                  lambda v: (DEFAULT_NODES, v, DEFAULT_PPS, DEFAULT_SPEED))

    if run_all or args.pps:
        run_sweep(ns3_path, "packetsPerSec", PPS_VALUES,
                  lambda v: (DEFAULT_NODES, DEFAULT_FLOWS, v, DEFAULT_SPEED))

    if run_all or args.speed:
        run_sweep(ns3_path, "speed", SPEED_VALUES,
                  lambda v: (DEFAULT_NODES, DEFAULT_FLOWS, DEFAULT_PPS, v))

    print(f"\n=== All experiments complete ===")
    print(f"Results saved to: {RESULTS_DIR}")
    print("Run 'python3 plot_wireless.py' to generate figures.")


if __name__ == "__main__":
    main()

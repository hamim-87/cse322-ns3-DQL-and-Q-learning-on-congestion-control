#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run all experiments for TCP-Int paper reproduction.

1. Traditional TCP variants (NewReno, Vegas, HighSpeed, Hybla, Yeah)
   - Runs ns3 directly (no OpenGym) with CWND and throughput tracing
2. TCP-Int RL training (100 episodes with Q-learning)
3. TCP-Int evaluation (final greedy episode with tracing)

Usage:
    python3 run_experiments.py                  # Run all experiments
    python3 run_experiments.py --traditional    # Only traditional TCP
    python3 run_experiments.py --tcpint         # Only TCP-Int
"""

import subprocess
import os
import sys
import time
import argparse
import socket
import numpy as np

# --- Configuration matching the paper ---
PAPER_PARAMS = {
    "bottleneck_bandwidth": "5Mbps",
    "bottleneck_delay": "2ms",
    "access_bandwidth": "10Mbps",
    "access_delay": "20ms",
    "mtu": "400",
}

TRADITIONAL_VARIANTS = ["TcpNewReno", "TcpVegas", "TcpHighSpeed", "TcpHybla", "TcpYeah"]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NUM_EPISODES = 100
TCP_INT_DURATION = 20       # seconds per episode
TRADITIONAL_DURATION = 250  # seconds for traditional variants

# The CMake build target is "project-wired" (hyphen), but the folder
# is "project_wired" (underscore).  ns3gym's start_sim_script() uses
# basename(cwd) which gives the wrong name, so we manage the ns-3
# subprocess ourselves with startSim=False.
SIM_TARGET = "project-wired"

# Monotonically increasing port to avoid TIME_WAIT collisions.
_port_counter = [5555]


def next_port():
    """Return a fresh port that is not in TIME_WAIT."""
    for _ in range(500):
        p = _port_counter[0]
        _port_counter[0] += 1
        if _port_counter[0] > 6500:
            _port_counter[0] = 5555
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return 5555


def find_ns3_path():
    """Find ns3 executable by walking up from current directory."""
    curr_path = os.path.dirname(os.path.abspath(__file__))
    while True:
        ns3_path = os.path.join(curr_path, "ns3")
        if os.path.isfile(ns3_path):
            return ns3_path
        parent = os.path.dirname(curr_path)
        if parent == curr_path:
            print("ERROR: Could not find 'ns3' executable in parent directories.")
            sys.exit(1)
        curr_path = parent


NS3_PATH = find_ns3_path()
NS3_DIR = os.path.dirname(NS3_PATH)


def start_sim_proc(port, sim_seed, duration, extra_args=""):
    """Launch the ns-3 project-wired simulation and return Popen handle."""
    sim_args = (
        f"{SIM_TARGET}"
        f" --openGymPort={port}"
        f" --simSeed={sim_seed}"
        f" --duration={duration}"
        f" --transport_prot=TcpRl"
        f" --bottleneck_bandwidth={PAPER_PARAMS['bottleneck_bandwidth']}"
        f" --bottleneck_delay={PAPER_PARAMS['bottleneck_delay']}"
        f" --access_bandwidth={PAPER_PARAMS['access_bandwidth']}"
        f" --access_delay={PAPER_PARAMS['access_delay']}"
        f" --mtu={PAPER_PARAMS['mtu']}"
    )
    if extra_args:
        sim_args += " " + extra_args
    cmd = f'{NS3_PATH} run "{sim_args}"'
    proc = subprocess.Popen(cmd, shell=True, cwd=NS3_DIR,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc


def run_traditional_tcp(ns3_path, variant, duration=250):
    """Run a single traditional TCP variant experiment."""
    ns3_dir = os.path.dirname(ns3_path)

    cwnd_file = os.path.join(RESULTS_DIR, f"cwnd_{variant}.csv")
    tp_file = os.path.join(RESULTS_DIR, f"tp_{variant}.csv")

    sim_args = (
        f"{SIM_TARGET}"
        f" --transport_prot={variant}"
        f" --bottleneck_bandwidth={PAPER_PARAMS['bottleneck_bandwidth']}"
        f" --bottleneck_delay={PAPER_PARAMS['bottleneck_delay']}"
        f" --access_bandwidth={PAPER_PARAMS['access_bandwidth']}"
        f" --access_delay={PAPER_PARAMS['access_delay']}"
        f" --mtu={PAPER_PARAMS['mtu']}"
        f" --duration={duration}"
        f" --cwndTraceFile={cwnd_file}"
        f" --throughputTraceFile={tp_file}"
    )

    cmd = f'{ns3_path} run "{sim_args}"'
    print(f"  Command: {cmd}")

    result = subprocess.run(cmd, shell=True, cwd=ns3_dir,
                            capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ERROR running {variant}:")
        print(result.stderr[-500:] if result.stderr else "No stderr")
    else:
        print(f"  {variant} completed successfully.")
        if result.stdout:
            # Print the last few lines
            lines = result.stdout.strip().split('\n')
            for line in lines[-5:]:
                print(f"    {line}")

    return result.returncode == 0


def run_tcp_int_training(num_episodes=100):
    """Run TCP-Int with Q-learning for multiple episodes."""
    # Monkey-patch deprecated numpy aliases before importing ns3gym.
    for _name, _alias in (("float", float), ("int", int), ("uint", np.uint32),
                          ("bool", bool), ("object", object)):
        if not hasattr(np, _name):
            setattr(np, _name, _alias)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from ns3gym import ns3env
    from tcp_int import TcpInt

    agent = TcpInt(alpha=0.1, gamma=0.95, epsilon=0.1)
    q_table_path = os.path.join(RESULTS_DIR, "q_table.pkl")
    agent.load_q_table(q_table_path)

    episode_cwnd_avgs = []
    episode_cwnd_maxs = []
    episode_rewards = []

    for ep in range(num_episodes):
        port = next_port()
        proc = start_sim_proc(port, sim_seed=ep, duration=TCP_INT_DURATION)
        time.sleep(1.0)

        env = None
        try:
            env = ns3env.Ns3Env(port=port, stepTime=0.5, startSim=False,
                                simSeed=ep, simArgs={}, debug=False)
            obs = env.reset()

            agent.reset_episode()

            reward = 0
            done = False
            info = None

            while True:
                action = agent.get_action(obs, reward, done, info)
                obs, reward, done, info = env.step(action)
                if done:
                    break

        except Exception as e:
            print(f"  Episode {ep} error: {e}")
            continue
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
            try:
                proc.communicate(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            time.sleep(0.3)

        avg_cwnd = np.mean(agent.cwnd_history) if agent.cwnd_history else 0
        max_cwnd = np.max(agent.cwnd_history) if agent.cwnd_history else 0

        episode_cwnd_avgs.append(avg_cwnd)
        episode_cwnd_maxs.append(max_cwnd)
        episode_rewards.append(agent.episode_reward)

        # Decay epsilon
        agent.epsilon = max(0.01, agent.epsilon * 0.99)

        print(f"  Episode {ep:3d}: steps={agent.step_count:5d}, "
              f"avg_cwnd={avg_cwnd:8.0f}, max_cwnd={max_cwnd:8.0f}, "
              f"reward={agent.episode_reward:8.1f}, epsilon={agent.epsilon:.3f}")

        agent.save_q_table(q_table_path)

    # Save learning curve data
    learning_data = np.column_stack([
        range(len(episode_cwnd_avgs)),
        episode_cwnd_avgs,
        episode_cwnd_maxs,
        episode_rewards
    ])
    np.savetxt(os.path.join(RESULTS_DIR, "learning_curve.csv"),
               learning_data, delimiter=",",
               header="episode,avg_cwnd,max_cwnd,total_reward",
               comments="")

    print(f"  Learning curve saved to results/learning_curve.csv")
    return agent


def run_tcp_int_evaluation(agent):
    """Run final TCP-Int evaluation with tracing enabled."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ns3gym import ns3env

    print("  Running evaluation episode (epsilon=0)...")
    agent.epsilon = 0.0
    agent.reset_episode()

    port = next_port()

    cwnd_file = os.path.join(RESULTS_DIR, "cwnd_TcpInt.csv")
    tp_file = os.path.join(RESULTS_DIR, "tp_TcpInt.csv")

    extra = f"--cwndTraceFile={cwnd_file} --throughputTraceFile={tp_file}"
    proc = start_sim_proc(port, sim_seed=999, duration=TCP_INT_DURATION,
                          extra_args=extra)
    time.sleep(1.0)

    env = None
    try:
        env = ns3env.Ns3Env(port=port, stepTime=0.5, startSim=False,
                            simSeed=999, simArgs={}, debug=False)
        obs = env.reset()

        reward = 0
        done = False
        info = None

        while True:
            action = agent.get_action(obs, reward, done, info)
            obs, reward, done, info = env.step(action)
            if done:
                break

    except Exception as e:
        print(f"  Evaluation error: {e}")
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            proc.communicate(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    avg_cwnd = np.mean(agent.cwnd_history) if agent.cwnd_history else 0
    max_cwnd = np.max(agent.cwnd_history) if agent.cwnd_history else 0
    print(f"  Evaluation: steps={agent.step_count}, "
          f"avg_cwnd={avg_cwnd:.0f}, max_cwnd={max_cwnd:.0f}")


def main():
    parser = argparse.ArgumentParser(description="Run TCP-Int paper experiments")
    parser.add_argument("--traditional", action="store_true",
                        help="Run only traditional TCP variants")
    parser.add_argument("--tcpint", action="store_true",
                        help="Run only TCP-Int training and evaluation")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES,
                        help=f"Number of TCP-Int training episodes (default: {NUM_EPISODES})")
    args = parser.parse_args()

    run_all = not args.traditional and not args.tcpint

    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Found ns3 at: {NS3_PATH}")

    if run_all or args.traditional:
        print("\n=== Running Traditional TCP Variants ===")
        for variant in TRADITIONAL_VARIANTS:
            print(f"\n--- {variant} (duration={TRADITIONAL_DURATION}s) ---")
            run_traditional_tcp(NS3_PATH, variant, duration=TRADITIONAL_DURATION)

    if run_all or args.tcpint:
        print(f"\n=== Running TCP-Int Training ({args.episodes} episodes) ===")
        agent = run_tcp_int_training(num_episodes=args.episodes)

        print("\n=== Running TCP-Int Evaluation ===")
        run_tcp_int_evaluation(agent)

    print("\n=== All experiments complete. ===")
    print(f"Results saved to: {RESULTS_DIR}")
    print("Run 'python3 plot_results.py' to generate figures.")


if __name__ == "__main__":
    main()

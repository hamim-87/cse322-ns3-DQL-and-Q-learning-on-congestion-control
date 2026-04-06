

import argparse
import csv
import os
import subprocess
import sys
import time
import socket

import numpy as np

# ns3gym (shipped with ns-3.40) references deprecated numpy aliases like
# np.float / np.int / np.uint. Numpy >=1.20 removed them. Monkey-patch
# before importing ns3env so we don't touch the ns3gym sources.
for _name, _alias in (("float", float), ("int", int), ("uint", np.uint32),
                      ("bool", bool), ("object", object)):
    if not hasattr(np, _name):
        setattr(np, _name, _alias)

from ns3gym import ns3env  # noqa: E402

# Prefer DQN (PyTorch). Fall back to tabular SARSA if torch is unavailable.
try:
    from wifi_dqn import DqnAgent
    AGENT_CLASS = DqnAgent
    AGENT_NAME = "dqn"
except Exception as e:
    print(f"[warn] torch unavailable ({e}); falling back to SARSA", file=sys.stderr)
    from wifi_sarsa import SarsaAgent
    AGENT_CLASS = SarsaAgent
    AGENT_NAME = "sarsa"


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results_wireless_rl")
MODEL_PATH = os.path.join(RESULTS_DIR, f"{AGENT_NAME}_model.pt")
LEARNING_CURVE_CSV = os.path.join(RESULTS_DIR, "learning_curve.csv")

# Same sweep grid as run_wireless.py (the fixed-rate baseline).
NODE_VALUES = [20, 40, 60, 80, 100]
FLOW_VALUES = [10, 20, 30, 40, 50]
PPS_VALUES = [100, 200, 300, 400, 500]  # initial pps for eval (RL adapts anyway)
SPEED_VALUES = [5, 10, 15, 20, 25]

DEFAULT_NODES = 20
DEFAULT_FLOWS = 10
DEFAULT_PPS = 100
DEFAULT_SPEED = 5
DEFAULT_AREA = 500
DEFAULT_SIMTIME = 50
DEFAULT_PACKETSIZE = 1024
STEP_TIME = 1.0
BASE_PORT = 5555

# Random mobility at the default (20 nodes, 5 m/s, 500 m) occasionally
# produces disconnected topologies with ~0 throughput (seeds 2, 4, 5, 12
# in the first 20). Those are useless training signals, so training
# cycles through a whitelist of pre-verified connected seeds instead.
GOOD_TRAIN_SEEDS = [1, 3, 6, 7, 8, 10, 11, 13, 14, 15,
                    16, 17, 18, 19, 20]


def find_ns3_path():
    d = HERE
    while True:
        candidate = os.path.join(d, "ns3")
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(d)
        if parent == d:
            print("ERROR: ns3 executable not found", file=sys.stderr)
            sys.exit(1)
        d = parent


NS3_PATH = find_ns3_path()
NS3_DIR = os.path.dirname(NS3_PATH)


def port_is_really_free(port, host="127.0.0.1"):
    """Strict free check: bind *without* SO_REUSEADDR so TIME_WAIT counts
    as busy. ZMQ holds sockets briefly after close, and we don't want
    two consecutive episodes landing on the same port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


# Monotonically increasing per-episode port counter. Each episode gets a
# fresh port so lingering sockets from the previous episode can't cause
# a bind collision or a cross-episode message.
_port_counter = [BASE_PORT]


def next_port():
    for _ in range(500):
        p = _port_counter[0]
        _port_counter[0] += 1
        if _port_counter[0] > BASE_PORT + 1000:
            _port_counter[0] = BASE_PORT
        if port_is_really_free(p):
            return p
    return BASE_PORT


def start_sim(port, scenario, sim_time=DEFAULT_SIMTIME, seed=1):
    """Launch ns-3 project-wireless-bonus and return the Popen handle.

    scenario: dict with keys nNodes, nFlows, pps, speed.
    """
    sim_args = (
        f"project-wireless-bonus"
        f" --rlEnabled=true"
        f" --openGymPort={port}"
        f" --stepTime={STEP_TIME}"
        f" --nNodes={scenario['nNodes']}"
        f" --nFlows={scenario['nFlows']}"
        f" --packetsPerSec={scenario['pps']}"
        f" --speed={scenario['speed']}"
        f" --packetSize={DEFAULT_PACKETSIZE}"
        f" --simTime={sim_time}"
        f" --areaSize={DEFAULT_AREA}"
        f" --seed={seed}"
    )
    cmd = f'{NS3_PATH} run "{sim_args}"'
    # Quiet ns-3 stdout so it doesn't clutter the training log.
    proc = subprocess.Popen(cmd, shell=True, cwd=NS3_DIR,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc


def wait_port_free(port, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if port_is_really_free(port):
            return True
        time.sleep(0.1)
    return False


def run_episode(agent, scenario, sim_time=DEFAULT_SIMTIME, seed=1,
                verbose=False):
    """Run one episode. Returns dict of final metrics."""
    port = next_port()
    proc = start_sim(port, scenario, sim_time=sim_time, seed=seed)

    # Give ns-3 a moment to get past the ./ns3 wrapper and start the
    # simulation proper. ns-3 is the ZMQ_REQ client and will queue /
    # block on recv once it tries to connect, so precise timing doesn't
    # matter — we just need Python to bind the port before the sim runs
    # past simTime of wall-clock time.
    time.sleep(1.0)

    env = None
    ep_reward = 0.0
    thr_samples = []
    final_csv = None
    final_stderr = None

    try:
        env = ns3env.Ns3Env(port=port, stepTime=STEP_TIME,
                            startSim=False, simSeed=seed,
                            simArgs={}, debug=False)
        obs = env.reset()
        done = False
        reward = 0.0
        info = ""
        agent.reset_episode()

        while True:
            action = agent.get_action(obs, reward, done, info)
            obs, reward, done, info = env.step(action)

            # Track throughput from info string.
            if isinstance(info, str) and "thr_kbps=" in info:
                try:
                    thr = float(info.split("thr_kbps=")[1].split("|")[0])
                    thr_samples.append(thr)
                except Exception:
                    pass

            if verbose:
                print(f"  step={agent.step_count} a={action} r={reward:.3f}"
                      f" info={info}")
            if done:
                # One final get_action call to let the agent ingest the last
                # transition (reward) for learning.
                agent.get_action(obs, reward, done, info)
                break

        ep_reward = agent.episode_reward
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        # Capture the final CSV line the C++ sim prints on exit.
        try:
            out, err = proc.communicate(timeout=15)
            final_csv = out.decode("utf-8", errors="replace").strip().splitlines()
            final_stderr = err.decode("utf-8", errors="replace")
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            final_csv = None
        # Give the OS a moment to fully release the ZMQ socket so the
        # next episode can reuse (or at least not clash with) this port.
        wait_port_free(port, timeout=3.0)

    # Debug: if no throughput samples collected, dump ns-3 stderr tail.
    if not thr_samples and final_stderr:
        tail = "\n".join(final_stderr.strip().splitlines()[-15:])
        if tail:
            print(f"  [debug port={port}] ns-3 stderr tail:\n{tail}")

    # Parse final CSV line (last non-empty line).
    thr_final = delay = pdr = drop = energy = 0.0
    if final_csv:
        for line in reversed(final_csv):
            line = line.strip()
            if line and "," in line:
                parts = line.split(",")
                if len(parts) == 5:
                    try:
                        thr_final = float(parts[0])
                        delay = float(parts[1])
                        pdr = float(parts[2])
                        drop = float(parts[3])
                        energy = float(parts[4])
                        break
                    except ValueError:
                        continue

    avg_thr = float(np.mean(thr_samples)) if thr_samples else 0.0

    if hasattr(agent, "end_episode"):
        agent.end_episode()

    return {
        "episode_reward": ep_reward,
        "avg_step_thr_kbps": avg_thr,
        "thr_kbps": thr_final,
        "delay_s": delay,
        "pdr_pct": pdr,
        "drop_ratio_pct": drop,
        "energy_j": energy,
    }


# ------------------------- Train / eval / smoke -------------------------

def do_train(episodes=100):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    agent = AGENT_CLASS(train=True)
    if agent.load(MODEL_PATH):
        print(f"Resumed {AGENT_NAME} model from {MODEL_PATH}")

    scenario = {"nNodes": DEFAULT_NODES, "nFlows": DEFAULT_FLOWS,
                "pps": DEFAULT_PPS, "speed": DEFAULT_SPEED}
    header = ["episode", "reward", "avg_step_thr_kbps", "thr_kbps",
              "pdr_pct", "drop_ratio_pct", "epsilon"]
    with open(LEARNING_CURVE_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for ep in range(1, episodes + 1):
            seed = GOOD_TRAIN_SEEDS[(ep - 1) % len(GOOD_TRAIN_SEEDS)]
            res = run_episode(agent, scenario,
                              sim_time=DEFAULT_SIMTIME, seed=seed)
            eps = getattr(agent, "epsilon", 0.0)
            writer.writerow([ep, f"{res['episode_reward']:.3f}",
                             f"{res['avg_step_thr_kbps']:.2f}",
                             f"{res['thr_kbps']:.2f}",
                             f"{res['pdr_pct']:.2f}",
                             f"{res['drop_ratio_pct']:.2f}",
                             f"{eps:.3f}"])
            f.flush()
            print(f"[train] ep={ep}/{episodes} reward={res['episode_reward']:.3f}"
                  f" thr={res['thr_kbps']:.1f} kbps"
                  f" pdr={res['pdr_pct']:.1f}%"
                  f" drop={res['drop_ratio_pct']:.1f}%"
                  f" eps={eps:.3f}")
            # Save every 10 episodes (and at end).
            if ep % 10 == 0 or ep == episodes:
                agent.save(MODEL_PATH)
    print(f"Training complete. Model: {MODEL_PATH}")
    print(f"Learning curve: {LEARNING_CURVE_CSV}")


def do_eval():
    """One greedy episode per sweep point, mirroring run_wireless.py's grid."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    agent = AGENT_CLASS(train=False)
    if not agent.load(MODEL_PATH):
        print(f"WARNING: no trained model at {MODEL_PATH}. Run --train first.")
    # Even in eval mode, keep epsilon at 0 for greedy action selection.
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0

    metrics = ["thr_kbps", "delay_s", "pdr_pct", "drop_ratio_pct", "energy_j"]

    def run_sweep(name, values, scenario_fn):
        rows = []
        print(f"\n--- eval sweep: {name} ---")
        for v in values:
            sc = scenario_fn(v)
            res = run_episode(agent, sc, sim_time=DEFAULT_SIMTIME, seed=1)
            row = {name: v}
            for m in metrics:
                row[m] = res[m]
            row["throughput_kbps"] = res["thr_kbps"]  # baseline-compatible alias
            rows.append(row)
            print(f"  {name}={v} -> thr={res['thr_kbps']:.1f} kbps"
                  f" pdr={res['pdr_pct']:.1f}%"
                  f" drop={res['drop_ratio_pct']:.1f}%")
        out = os.path.join(RESULTS_DIR, f"vary_{name}.csv")
        # Use same column names as baseline `run_wireless.py` so plots can
        # do paired comparison without remapping.
        base_fields = [name, "throughput_kbps", "delay_s", "pdr_pct",
                       "drop_ratio_pct", "energy_j"]
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=base_fields,
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"  saved {out}")

    run_sweep("nNodes", NODE_VALUES,
              lambda v: {"nNodes": v, "nFlows": DEFAULT_FLOWS,
                         "pps": DEFAULT_PPS, "speed": DEFAULT_SPEED})
    run_sweep("nFlows", FLOW_VALUES,
              lambda v: {"nNodes": DEFAULT_NODES, "nFlows": v,
                         "pps": DEFAULT_PPS, "speed": DEFAULT_SPEED})
    run_sweep("packetsPerSec", PPS_VALUES,
              lambda v: {"nNodes": DEFAULT_NODES, "nFlows": DEFAULT_FLOWS,
                         "pps": v, "speed": DEFAULT_SPEED})
    run_sweep("speed", SPEED_VALUES,
              lambda v: {"nNodes": DEFAULT_NODES, "nFlows": DEFAULT_FLOWS,
                         "pps": DEFAULT_PPS, "speed": v})
    print("\nEval complete.")


def do_smoke():
    agent = AGENT_CLASS(train=True)
    scenario = {"nNodes": DEFAULT_NODES, "nFlows": DEFAULT_FLOWS,
                "pps": DEFAULT_PPS, "speed": DEFAULT_SPEED}
    res = run_episode(agent, scenario, sim_time=20, seed=1, verbose=True)
    print(f"\nSmoke result: reward={res['episode_reward']:.3f}"
          f" thr={res['thr_kbps']:.1f} kbps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()

    print(f"Agent: {AGENT_NAME}")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.smoke:
        do_smoke()
    if args.train:
        do_train(episodes=args.episodes)
    if args.eval:
        do_eval()
    if not (args.smoke or args.train or args.eval):
        print("Nothing to do. Use --train, --eval, or --smoke.")


if __name__ == "__main__":
    main()

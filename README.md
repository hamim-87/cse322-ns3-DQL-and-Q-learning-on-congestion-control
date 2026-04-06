# NS-3 OpenGym Reinforcement Learning for Network Simulation

This project implements reinforcement learning (RL) agents for network simulation using **ns-3** (Network Simulator 3) with the **ns3-gym** OpenAI Gym interface. The project focuses on TCP congestion control optimization and wireless network rate adaptation using Deep Q-Networks (DQN) and other RL algorithms.

## 📁 Project Structure

```
contrib/opengym/examples/
├── DQN implementation/     # Deep Q-Network for wireless rate adaptation
├── paper_implement/        # TCP congestion control baseline implementation
├── project_wired/          # Wired (point-to-point dumbbell) network experiments
├── project_wireless/       # Wireless (802.11) network experiments
└── README.md
```

### Folder Descriptions

#### 1. DQN Implementation (`DQN implementation/`)
Deep Q-Network implementation for wireless network optimization:
- **`wifi_dqn.py`** - DQN agent with experience replay and target network
- **`wifi_sarsa.py`** - SARSA agent as fallback when PyTorch unavailable
- **`wifi_base.py`** - Base agent class and observation parsing utilities
- **`run_rl_wireless.py`** - Training and evaluation script for RL agents
- **`plot_rl_wireless.py`** - Visualization of RL training results
- **`wifi-rl-env.cc/h`** - ns-3 RL environment interface (C++)
- **`wifi-rl.cc/h`** - ns-3 wireless simulation with RL integration

#### 2. Paper Implementation (`paper_implement/`)
TCP congestion control reference implementation:
- **`tcp_base.py`** - Base TCP agent classes (event-based and time-based)
- **`tcp_newreno.py`** - TCP NewReno implementation
- **`tcp_int.py`** - TCP with intelligent control
- **`run_experiments.py`** - Experiment runner
- **`plot_results.py`** - Result visualization
- **`tcp-rl-env.cc/h`** - ns-3 TCP RL environment (C++)
- **`tcp-rl.cc/h`** - ns-3 TCP simulation module

#### 3. Project Wired (`project_wired/`)
Wired network experiments using point-to-point dumbbell topology:
- **`run_wired.py`** - Main experiment script
- **`plot_wired.py`** - Visualization for wired experiments
- **Parameter sweeps**: Nodes (20-100), Flows (10-50), Packets/sec (100-500)
- **Metrics**: Throughput, Delay, PDR, Drop Ratio

#### 4. Project Wireless (`project_wireless/`)
Wireless 802.11 network experiments with mobile nodes:
- **`run_wireless.py`** - Main experiment script
- **`plot_wireless.py`** - Visualization for wireless experiments
- **Parameter sweeps**: Nodes, Flows, Packets/sec, Node Speed (5-25 m/s)
- **Metrics**: Throughput, Delay, PDR, Drop Ratio, Energy Consumption

## 🔧 Requirements

### System Requirements
- **ns-3.40** (Network Simulator)
- **Python 3.8+**
- **C++ compiler** (g++ 9+ recommended)

### Python Dependencies

Install dependencies via pip:

```bash
pip install -r requirements.txt
```

#### `requirements.txt`:
```
cloudpickle==3.1.2
contourpy==1.3.3
cycler==0.12.1
fonttools==4.62.1
gym==0.26.2
gym-notices==0.1.0
kiwisolver==1.5.0
matplotlib==3.10.8
-e git+https://github.com/tkn-tub/ns3-gym.git@cfff7f3217b7da2c263c717a4540d6adf189eeb1#egg=ns3gym&subdirectory=model/ns3gym
numpy==2.4.2
packaging==26.0
pillow==12.2.0
protobuf==3.20.3
pyparsing==3.3.2
python-dateutil==2.9.0.post0
pyzmq==27.1.0
six==1.17.0
```

#### Additional Dependencies for DQN:
```bash
pip install torch  # PyTorch for DQN agent
```

## 🚀 Installation

### 1. Build ns-3 with OpenGym

```bash
# Navigate to ns-3 directory
cd ns-allinone-3.40/ns-3.40

# Configure with examples enabled
./ns3 configure --enable-examples

# Build ns-3
./ns3 build
```

### 2. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

## 📊 Usage

### Running Wired Network Experiments

```bash
cd contrib/opengym/examples/project_wired

# Run all experiments
python3 run_wired.py

# Run specific parameter sweeps
python3 run_wired.py --nodes   # Vary number of nodes
python3 run_wired.py --flows   # Vary number of flows
python3 run_wired.py --pps     # Vary packets per second

# Generate plots
python3 plot_wired.py
```

### Running Wireless Network Experiments

```bash
cd contrib/opengym/examples/project_wireless

# Run all experiments
python3 run_wireless.py

# Run specific parameter sweeps
python3 run_wireless.py --nodes
python3 run_wireless.py --flows
python3 run_wireless.py --pps
python3 run_wireless.py --speed  # Vary node mobility speed

# Generate plots
python3 plot_wireless.py
```

### Training DQN Agent

```bash
cd "contrib/opengym/examples/DQN implementation"

# Smoke test (quick validation)
python3 run_rl_wireless.py --smoke

# Train the DQN agent
python3 run_rl_wireless.py --train --episodes 100

# Evaluate trained model
python3 run_rl_wireless.py --eval

# Generate learning curve plots
python3 plot_rl_wireless.py
```

## 📈 Metrics Collected

| Metric | Description | Unit |
|--------|-------------|------|
| **Throughput** | Network data transfer rate | Kbps |
| **Delay** | End-to-end packet delay | seconds |
| **PDR** | Packet Delivery Ratio | % |
| **Drop Ratio** | Packet drop percentage | % |
| **Energy** | Total energy consumption (wireless only) | Joules |

## 🧪 Experiment Parameters

### Default Configuration

| Parameter | Wired | Wireless |
|-----------|-------|----------|
| Nodes | 20 | 20 |
| Flows | 10 | 10 |
| Packets/sec | 100 | 100 |
| Speed | N/A | 5 m/s |
| Area Size | N/A | 500 m |
| Simulation Time | 50 s | 50 s |
| Packet Size | 1024 bytes | 1024 bytes |

### Parameter Sweep Ranges

- **Number of Nodes**: 20, 40, 60, 80, 100
- **Number of Flows**: 10, 20, 30, 40, 50
- **Packets per Second**: 100, 200, 300, 400, 500
- **Node Speed** (wireless): 5, 10, 15, 20, 25 m/s

## 🤖 DQN Agent Details

The DQN implementation includes:

- **Network Architecture**: 2-layer MLP with ReLU activations
- **Experience Replay**: Buffer size of 10,000 transitions
- **Target Network**: Synchronized every 100 gradient steps
- **ε-greedy Exploration**: Decays from 1.0 to 0.05
- **Optimizer**: Adam with learning rate 1e-3
- **Loss Function**: Smooth L1 (Huber) Loss

### State Space
- Wireless channel metrics
- Throughput observations
- Network congestion indicators

### Action Space
- Rate adaptation decisions for wireless transmission

## 📂 Output Files

Results are saved in the `results/` subdirectory of each project:

```
results/
├── vary_nNodes.csv       # Node variation results
├── vary_nFlows.csv       # Flow variation results
├── vary_packetsPerSec.csv # Packet rate results
├── vary_speed.csv        # Speed variation (wireless)
└── *.png                 # Generated plots
```

For DQN training:
```
results_wireless_rl/
├── learning_curve.csv    # Training progress
├── dqn_model.pt          # Saved model weights
└── vary_*.csv            # Evaluation results
```

## 🔬 TCP Congestion Control

The TCP implementation supports:

- **Event-based control**: Responds to ACKs and loss events
- **Time-based control**: Periodic state observation and action

### Observable State (Event-based)
- Socket UUID, Node ID
- Current cwnd, ssthresh
- Segment size, segments ACKed
- RTT (last, min)
- Congestion state (OPEN, DISORDER, RECOVERY, LOSS)
- ECN state

## 📚 References

- [ns-3 Network Simulator](https://www.nsnam.org/)
- [ns3-gym: OpenAI Gym for ns-3](https://github.com/tkn-tub/ns3-gym)
- [Deep Q-Network (DQN)](https://www.nature.com/articles/nature14236)

## 📄 License

This project is built on top of ns-3 which is licensed under the GNU GPLv2 license.

## 👥 Authors

- Based on ns3-gym by Piotr Gawlowicz (TU Berlin)
- Extended implementations for wired/wireless network experiments

## 🐛 Troubleshooting

### Common Issues

1. **NumPy compatibility**: The project includes patches for deprecated NumPy aliases (`np.float`, `np.int`). These are handled automatically in the runner scripts.

2. **Port conflicts**: The RL training uses ZMQ ports starting at 5555. If you encounter binding errors, ensure no other ns-3 simulations are running.

3. **PyTorch not found**: If PyTorch is unavailable, the DQN implementation falls back to tabular SARSA.

4. **Build errors**: Ensure ns-3 is properly configured with `--enable-examples` before building.

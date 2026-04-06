

#ifndef WIFI_RL_ENV_H
#define WIFI_RL_ENV_H

#include "ns3/opengym-module.h"
#include "ns3/nstime.h"
#include "ns3/flow-monitor.h"
#include <vector>

namespace ns3 {

class WifiRlController;

class WifiGymEnv : public OpenGymEnv
{
public:
  WifiGymEnv();
  WifiGymEnv(Time stepInterval);
  virtual ~WifiGymEnv();
  static TypeId GetTypeId(void);
  virtual void DoDispose();

  // OpenGym interface
  virtual Ptr<OpenGymSpace> GetActionSpace();
  virtual Ptr<OpenGymSpace> GetObservationSpace();
  virtual bool GetGameOver();
  virtual Ptr<OpenGymDataContainer> GetObservation();
  virtual float GetReward();
  virtual std::string GetExtraInfo();
  virtual bool ExecuteActions(Ptr<OpenGymDataContainer> action);

  // Wiring
  void SetController(Ptr<WifiRlController> ctrl);
  void SetFlowMonitor(Ptr<FlowMonitor> mon);
  void SetScenario(uint32_t nNodes, uint32_t nFlows, double simTime);

  // Kick off the periodic step schedule at (startTime).
  void StartPeriodic(Time startTime);

  // Action index -> pps mapping (static for Python-side knowledge).
  static const std::vector<uint32_t>& GetActionRates();

private:
  void StepNotify();

  // Step state
  Time m_stepInterval;
  bool m_started {false};
  bool m_isGameOver {false};

  // Scenario metadata (for state normalization)
  uint32_t m_nNodes {20};
  uint32_t m_nFlows {10};
  double m_simTime {50.0};

  // Reference to flow monitor (borrowed)
  Ptr<FlowMonitor> m_flowMon;
  Ptr<WifiRlController> m_controller;

  // Previous flow monitor totals (for per-step delta)
  uint64_t m_prevRxBytes {0};
  uint64_t m_prevTxPackets {0};
  uint64_t m_prevRxPackets {0};
  double m_prevDelaySumS {0.0};

  // Cached per-step metrics used for reward/obs.
  float m_lastThroughputKbps {0.0f};
  float m_lastPdr {0.0f};
  float m_lastDelayS {0.0f};
  float m_lastDropRatio {0.0f};
  float m_lastReward {0.0f};

  // Current action (pps); initialized to a middle rate.
  uint32_t m_currentRateIdx {1}; // default 100 pps (index 1)
};

} 

#endif 

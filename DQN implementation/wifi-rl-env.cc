/* -*-  Mode: C++; c-file-style: "gnu"; indent-tabs-mode:nil; -*- */

#include "wifi-rl-env.h"
#include "wifi-rl.h"

#include "ns3/core-module.h"
#include "ns3/simulator.h"
#include "ns3/log.h"
#include "ns3/flow-monitor.h"

#include <sstream>
#include <algorithm>

namespace ns3 {

NS_LOG_COMPONENT_DEFINE("WifiGymEnv");
NS_OBJECT_ENSURE_REGISTERED(WifiGymEnv);

// Discrete action -> packets/sec mapping.
static const std::vector<uint32_t> g_actionRates = {
    50, 100, 200, 300, 500, 750, 1000
};

const std::vector<uint32_t>&
WifiGymEnv::GetActionRates()
{
  return g_actionRates;
}

WifiGymEnv::WifiGymEnv()
  : m_stepInterval(Seconds(1.0))
{
  NS_LOG_FUNCTION(this);
}

WifiGymEnv::WifiGymEnv(Time stepInterval)
  : m_stepInterval(stepInterval)
{
  NS_LOG_FUNCTION(this);
}

WifiGymEnv::~WifiGymEnv()
{
  NS_LOG_FUNCTION(this);
}

TypeId
WifiGymEnv::GetTypeId()
{
  static TypeId tid = TypeId("ns3::WifiGymEnv")
    .SetParent<OpenGymEnv>()
    .SetGroupName("OpenGym")
    .AddConstructor<WifiGymEnv>();
  return tid;
}

void
WifiGymEnv::DoDispose()
{
  NS_LOG_FUNCTION(this);
  m_flowMon = nullptr;
  m_controller = nullptr;
}

void
WifiGymEnv::SetController(Ptr<WifiRlController> ctrl)
{
  m_controller = ctrl;
}

void
WifiGymEnv::SetFlowMonitor(Ptr<FlowMonitor> mon)
{
  m_flowMon = mon;
}

void
WifiGymEnv::SetScenario(uint32_t nNodes, uint32_t nFlows, double simTime)
{
  m_nNodes = nNodes;
  m_nFlows = nFlows;
  m_simTime = simTime;
}

void
WifiGymEnv::StartPeriodic(Time startTime)
{
  NS_LOG_FUNCTION(this << startTime);
  Simulator::Schedule(startTime, &WifiGymEnv::StepNotify, this);
}

void
WifiGymEnv::StepNotify()
{
  NS_LOG_FUNCTION(this);


  uint64_t rxBytes = 0;
  uint64_t txPackets = 0;
  uint64_t rxPackets = 0;
  double delaySumS = 0.0;

  if (m_flowMon)
  {
    m_flowMon->CheckForLostPackets();
    auto stats = m_flowMon->GetFlowStats();
    for (auto& kv : stats)
    {
      rxBytes += kv.second.rxBytes;
      txPackets += kv.second.txPackets;
      rxPackets += kv.second.rxPackets;
      delaySumS += kv.second.delaySum.GetSeconds();
    }
  }

  uint64_t dRxBytes = rxBytes - m_prevRxBytes;
  uint64_t dTxPkts = txPackets - m_prevTxPackets;
  uint64_t dRxPkts = rxPackets - m_prevRxPackets;
  double dDelayS = delaySumS - m_prevDelaySumS;

  m_prevRxBytes = rxBytes;
  m_prevTxPackets = txPackets;
  m_prevRxPackets = rxPackets;
  m_prevDelaySumS = delaySumS;

  double stepSec = m_stepInterval.GetSeconds();
  double thrKbps = (stepSec > 0) ? (dRxBytes * 8.0 / (stepSec * 1000.0)) : 0.0;
  double pdr = (dTxPkts > 0) ? ((double)dRxPkts / dTxPkts) : 0.0;
  double drop = (dTxPkts > 0) ? (1.0 - pdr) : 0.0;
  double avgDelay = (dRxPkts > 0) ? (dDelayS / dRxPkts) : 0.0;

  m_lastThroughputKbps = (float)thrKbps;
  m_lastPdr = (float)pdr;
  m_lastDelayS = (float)avgDelay;
  m_lastDropRatio = (float)drop;


  m_lastReward = (float)(thrKbps / 1000.0 - 0.5 * drop);


  Notify();


  if (Simulator::Now() + m_stepInterval < Seconds(m_simTime - 0.5))
  {
    Simulator::Schedule(m_stepInterval, &WifiGymEnv::StepNotify, this);
  }
  else
  {
    m_isGameOver = true;
  }
}

Ptr<OpenGymSpace>
WifiGymEnv::GetActionSpace()
{
  Ptr<OpenGymDiscreteSpace> space = CreateObject<OpenGymDiscreteSpace>(g_actionRates.size());
  return space;
}

Ptr<OpenGymSpace>
WifiGymEnv::GetObservationSpace()
{
  uint32_t dim = 7;
  float low = 0.0f;
  float high = 1.0f;
  std::vector<uint32_t> shape = {dim,};
  std::string dtype = TypeNameGet<float>();
  Ptr<OpenGymBoxSpace> box = CreateObject<OpenGymBoxSpace>(low, high, shape, dtype);
  return box;
}

bool
WifiGymEnv::GetGameOver()
{
  return m_isGameOver;
}

Ptr<OpenGymDataContainer>
WifiGymEnv::GetObservation()
{
  std::vector<uint32_t> shape = {7,};
  Ptr<OpenGymBoxContainer<float>> box = CreateObject<OpenGymBoxContainer<float>>(shape);


  float thrN = std::min(1.0f, m_lastThroughputKbps / 2000.0f);
  float pdrN = std::min(1.0f, std::max(0.0f, m_lastPdr));
  float delN = std::min(1.0f, m_lastDelayS);
  float rateN = (float)m_currentRateIdx / (float)(g_actionRates.size() - 1);
  float flowsN = std::min(1.0f, (float)m_nFlows / 50.0f);
  float nodesN = std::min(1.0f, (float)m_nNodes / 100.0f);
  float progN = (float)(Simulator::Now().GetSeconds() / m_simTime);

  box->AddValue(thrN);
  box->AddValue(pdrN);
  box->AddValue(delN);
  box->AddValue(rateN);
  box->AddValue(flowsN);
  box->AddValue(nodesN);
  box->AddValue(progN);
  return box;
}

float
WifiGymEnv::GetReward()
{
  return m_lastReward;
}

std::string
WifiGymEnv::GetExtraInfo()
{
  std::ostringstream os;
  os << "thr_kbps=" << m_lastThroughputKbps
     << "|pdr=" << m_lastPdr
     << "|delay_s=" << m_lastDelayS
     << "|drop=" << m_lastDropRatio
     << "|rate_pps=" << g_actionRates[m_currentRateIdx];
  return os.str();
}

bool
WifiGymEnv::ExecuteActions(Ptr<OpenGymDataContainer> action)
{
  Ptr<OpenGymDiscreteContainer> dc = DynamicCast<OpenGymDiscreteContainer>(action);
  if (!dc)
  {
    NS_LOG_WARN("WifiGymEnv::ExecuteActions received non-discrete action");
    return false;
  }
  uint32_t idx = dc->GetValue();
  if (idx >= g_actionRates.size())
  {
    idx = g_actionRates.size() - 1;
  }
  m_currentRateIdx = idx;

  if (m_controller)
  {
    m_controller->SetFlowsRate(g_actionRates[idx]);
  }
  return true;
}

} 
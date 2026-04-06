
#include "wifi-rl.h"
#include "ns3/log.h"
#include "ns3/data-rate.h"
#include "ns3/onoff-application.h"
#include <sstream>

namespace ns3 {

NS_LOG_COMPONENT_DEFINE("WifiRlController");
NS_OBJECT_ENSURE_REGISTERED(WifiRlController);

TypeId
WifiRlController::GetTypeId()
{
  static TypeId tid = TypeId("ns3::WifiRlController")
    .SetParent<Object>()
    .SetGroupName("OpenGym")
    .AddConstructor<WifiRlController>();
  return tid;
}

WifiRlController::WifiRlController() = default;
WifiRlController::~WifiRlController() = default;

void
WifiRlController::SetPacketSize(uint32_t bytes)
{
  m_packetSize = bytes;
}

void
WifiRlController::AddFlowApp(Ptr<OnOffApplication> app)
{
  m_apps.push_back(app);
}

void
WifiRlController::SetFlowsRate(uint32_t packetsPerSec)
{
  m_currentPps = packetsPerSec;
  uint64_t bps = (uint64_t)packetsPerSec * (uint64_t)m_packetSize * 8ULL;
  std::ostringstream os;
  os << bps << "bps";
  DataRate dr(os.str());
  for (auto& app : m_apps)
  {
    if (app)
    {
      app->SetAttribute("DataRate", DataRateValue(dr));
    }
  }
  NS_LOG_INFO("WifiRlController: SetFlowsRate pps=" << packetsPerSec
              << " (" << bps << " bps) on " << m_apps.size() << " flows");
}

} // namespace ns3

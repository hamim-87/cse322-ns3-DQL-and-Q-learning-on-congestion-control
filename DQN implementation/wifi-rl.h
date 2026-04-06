

#ifndef WIFI_RL_H
#define WIFI_RL_H

#include "ns3/object.h"
#include "ns3/on-off-helper.h"
#include "ns3/application-container.h"
#include "ns3/onoff-application.h"
#include <vector>

namespace ns3 {

class WifiRlController : public Object
{
public:
  static TypeId GetTypeId();

  WifiRlController();
  virtual ~WifiRlController();

  void SetPacketSize(uint32_t bytes);
  void AddFlowApp(Ptr<OnOffApplication> app);

  // Change the DataRate of every registered OnOff app to the given
  // packets-per-second level (assuming constant packet size).
  void SetFlowsRate(uint32_t packetsPerSec);

  uint32_t GetCurrentPps() const { return m_currentPps; }

private:
  std::vector<Ptr<OnOffApplication>> m_apps;
  uint32_t m_packetSize {1024};
  uint32_t m_currentPps {100};
};

} // namespace ns3

#endif // WIFI_RL_H

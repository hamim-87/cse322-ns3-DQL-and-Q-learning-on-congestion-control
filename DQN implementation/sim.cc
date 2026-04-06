

#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <cmath>

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/wifi-module.h"
#include "ns3/mobility-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/energy-module.h"
#include "ns3/wifi-radio-energy-model-helper.h"
#include "ns3/olsr-helper.h"
#include "ns3/opengym-module.h"

#include "wifi-rl-env.h"
#include "wifi-rl.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("WirelessRlSim");

int
main(int argc, char* argv[])
{
    // --- Defaults ---
    uint32_t nNodes = 20;
    uint32_t nFlows = 10;
    uint32_t packetsPerSec = 100;
    double speed = 5.0;
    uint32_t packetSize = 1024;
    double simTime = 50.0;
    double areaSize = 500.0;
    uint32_t seed = 1;
    bool rlEnabled = false;
    uint32_t openGymPort = 5555;
    double stepTime = 1.0;

    CommandLine cmd;
    cmd.AddValue("nNodes", "Number of wireless nodes", nNodes);
    cmd.AddValue("nFlows", "Number of UDP flows", nFlows);
    cmd.AddValue("packetsPerSec", "Initial packets per second per flow", packetsPerSec);
    cmd.AddValue("speed", "Max node speed m/s (0 = static)", speed);
    cmd.AddValue("packetSize", "UDP packet size bytes", packetSize);
    cmd.AddValue("simTime", "Simulation duration seconds", simTime);
    cmd.AddValue("areaSize", "Side length of square area meters", areaSize);
    cmd.AddValue("seed", "Random seed", seed);
    cmd.AddValue("rlEnabled", "Enable OpenGym RL agent (true/false)", rlEnabled);
    cmd.AddValue("openGymPort", "ZMQ port for OpenGym", openGymPort);
    cmd.AddValue("stepTime", "RL env step interval seconds", stepTime);
    cmd.Parse(argc, argv);

    SeedManager::SetSeed(seed);
    SeedManager::SetRun(seed);

    // --- Nodes ---
    NodeContainer nodes;
    nodes.Create(nNodes);

    // --- WiFi 802.11b ad-hoc ---
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211b);
    wifi.SetRemoteStationManager("ns3::AarfWifiManager");

    YansWifiPhyHelper wifiPhy;
    YansWifiChannelHelper wifiChannel = YansWifiChannelHelper::Default();
    wifiPhy.SetChannel(wifiChannel.Create());

    WifiMacHelper wifiMac;
    wifiMac.SetType("ns3::AdhocWifiMac");

    NetDeviceContainer devices = wifi.Install(wifiPhy, wifiMac, nodes);

    // --- Mobility ---
    MobilityHelper mobility;
    std::ostringstream xStr, yStr;
    xStr << "ns3::UniformRandomVariable[Min=0.0|Max=" << areaSize << "]";
    yStr << "ns3::UniformRandomVariable[Min=0.0|Max=" << areaSize << "]";

    mobility.SetPositionAllocator("ns3::RandomRectanglePositionAllocator",
                                  "X", StringValue(xStr.str()),
                                  "Y", StringValue(yStr.str()));

    if (speed > 0.0)
    {
        ObjectFactory posFactory;
        posFactory.SetTypeId("ns3::RandomRectanglePositionAllocator");
        posFactory.Set("X", StringValue(xStr.str()));
        posFactory.Set("Y", StringValue(yStr.str()));
        Ptr<PositionAllocator> waypointAlloc =
            posFactory.Create()->GetObject<PositionAllocator>();

        std::ostringstream speedStr;
        speedStr << "ns3::UniformRandomVariable[Min=1.0|Max=" << speed << "]";

        mobility.SetMobilityModel(
            "ns3::RandomWaypointMobilityModel",
            "Speed", StringValue(speedStr.str()),
            "Pause", StringValue("ns3::ConstantRandomVariable[Constant=1.0]"),
            "PositionAllocator", PointerValue(waypointAlloc));
    }
    else
    {
        mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    }
    mobility.Install(nodes);

    // --- Internet stack with OLSR ---
    OlsrHelper olsr;
    Ipv4ListRoutingHelper routingList;
    routingList.Add(olsr, 10);

    InternetStackHelper internet;
    internet.SetRoutingHelper(routingList);
    internet.Install(nodes);

    Ipv4AddressHelper ipv4;
    ipv4.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer interfaces = ipv4.Assign(devices);

    // --- Energy model ---
    double initialEnergy = 100.0;
    BasicEnergySourceHelper basicSourceHelper;
    basicSourceHelper.Set("BasicEnergySourceInitialEnergyJ", DoubleValue(initialEnergy));
    EnergySourceContainer sources = basicSourceHelper.Install(nodes);

    WifiRadioEnergyModelHelper radioEnergyHelper;
    radioEnergyHelper.Install(devices, sources);

    // --- UDP OnOff applications ---
    Ptr<WifiRlController> rlController;
    if (rlEnabled)
    {
        rlController = CreateObject<WifiRlController>();
        rlController->SetPacketSize(packetSize);
    }

    uint16_t basePort = 9000;
    double startTime = 10.0; // wait for OLSR convergence

    for (uint32_t i = 0; i < nFlows; i++)
    {
        uint32_t src = i % nNodes;
        uint32_t dst = (src + 1 + (i / nNodes)) % nNodes;
        if (dst == src) { dst = (dst + 1) % nNodes; }

        uint16_t port = basePort + i;

        PacketSinkHelper sinkHelper("ns3::UdpSocketFactory",
                                    InetSocketAddress(Ipv4Address::GetAny(), port));
        ApplicationContainer sinkApp = sinkHelper.Install(nodes.Get(dst));
        sinkApp.Start(Seconds(0.0));
        sinkApp.Stop(Seconds(simTime));

        OnOffHelper onoff("ns3::UdpSocketFactory",
                          InetSocketAddress(interfaces.GetAddress(dst), port));
        onoff.SetAttribute("PacketSize", UintegerValue(packetSize));
        uint64_t dataRateBps = (uint64_t)packetsPerSec * packetSize * 8;
        std::ostringstream rateStr;
        rateStr << dataRateBps << "bps";
        onoff.SetAttribute("DataRate", DataRateValue(DataRate(rateStr.str())));
        onoff.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1.0]"));
        onoff.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0.0]"));

        ApplicationContainer srcApp = onoff.Install(nodes.Get(src));
        srcApp.Start(Seconds(startTime));
        srcApp.Stop(Seconds(simTime - 1.0));

        if (rlController)
        {
            Ptr<OnOffApplication> oapp = DynamicCast<OnOffApplication>(srcApp.Get(0));
            if (oapp) { rlController->AddFlowApp(oapp); }
        }
    }

    // --- Flow monitor ---
    FlowMonitorHelper flowmonHelper;
    Ptr<FlowMonitor> flowmon = flowmonHelper.InstallAll();

    // --- Optional: wire up OpenGym ---
    Ptr<OpenGymInterface> openGymInterface;
    Ptr<WifiGymEnv> gymEnv;
    if (rlEnabled)
    {
        openGymInterface = CreateObject<OpenGymInterface>(openGymPort);
        gymEnv = CreateObject<WifiGymEnv>(Seconds(stepTime));
        gymEnv->SetScenario(nNodes, nFlows, simTime);
        gymEnv->SetController(rlController);
        gymEnv->SetFlowMonitor(flowmon);
        gymEnv->SetOpenGymInterface(openGymInterface);
        // First step right after apps start, then every stepTime seconds.
        gymEnv->StartPeriodic(Seconds(startTime + stepTime));
    }

    // --- Run ---
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    // --- Final metrics (same format as scratch/wireless-sim.cc for
    //     compatibility with the baseline run_wireless.py parser). ---
    flowmon->CheckForLostPackets();
    FlowMonitor::FlowStatsContainer stats = flowmon->GetFlowStats();

    double totalThroughputKbps = 0.0;
    double totalDelay = 0.0;
    uint64_t totalRxPackets = 0;
    uint64_t totalTxPackets = 0;
    uint32_t flowsWithRx = 0;

    double effectiveTime = simTime - (startTime + 1.0);

    for (auto& kv : stats)
    {
        FlowMonitor::FlowStats fs = kv.second;
        totalTxPackets += fs.txPackets;
        totalRxPackets += fs.rxPackets;
        totalThroughputKbps += fs.rxBytes * 8.0 / (effectiveTime * 1000.0);
        if (fs.rxPackets > 0)
        {
            totalDelay += fs.delaySum.GetSeconds() / fs.rxPackets;
            flowsWithRx++;
        }
    }

    double avgDelayS = (flowsWithRx > 0) ? (totalDelay / flowsWithRx) : 0.0;
    double pdr = (totalTxPackets > 0) ? ((double)totalRxPackets / totalTxPackets * 100.0) : 0.0;
    double dropRatio = (totalTxPackets > 0)
            ? ((double)(totalTxPackets - totalRxPackets) / totalTxPackets * 100.0) : 0.0;

    double totalEnergyConsumed = 0.0;
    for (uint32_t i = 0; i < nodes.GetN(); i++)
    {
        double remaining = sources.Get(i)->GetRemainingEnergy();
        totalEnergyConsumed += (initialEnergy - remaining);
    }

    if (openGymInterface)
    {
        openGymInterface->NotifySimulationEnd();
    }

    // CSV line: throughput(Kbps), delay(s), pdr(%), dropRatio(%), energy(J)
    std::cout << totalThroughputKbps << ","
              << avgDelayS << ","
              << pdr << ","
              << dropRatio << ","
              << totalEnergyConsumed << std::endl;

    Simulator::Destroy();
    return 0;
}

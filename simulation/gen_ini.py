UES = [5, 10]
MOB = {"static": "0mps", "pedestrian": "1.5mps", "vehicular": "15mps"}
TRAF = {"low": "20ms", "high": "2.5ms", "overload": "x"}
STRESS = lambda u, m, t: t == "overload"
ACT = {"power_up":     {"**.eNodeBTxPower": "31"},
       "sched_change": {"**.mac.schedulingDisciplineDl": '"PF"', "**.nrMac.schedulingDisciplineDl": '"PF"'},
       "load_reduce":  {}}

HEAD = """[General]
network = simu5g.simulations.NR.networks.SingleCell_Standalone
sim-time-limit = 60s
repeat = 3
seed-set = ${repetition}
output-scalar-file = ${resultdir}/${configname}/${repetition}.sca
output-vector-file = ${resultdir}/${configname}/${repetition}.vec
**.routingRecorder.enabled = false
*.configurator.config = xmldoc("./demo.xml")

**.mobility.constraintAreaMinX = 0m
**.mobility.constraintAreaMaxX = 1000m
**.mobility.constraintAreaMinY = 0m
**.mobility.constraintAreaMaxY = 1000m
**.mobility.constraintAreaMinZ = 0m
**.mobility.constraintAreaMaxZ = 0m
**.mobility.initFromDisplayString = false
**.numBands = 50
**.ueTxPower = 26
**.eNodeBTxPower = 25
**.targetBler = 0.01
**.blerShift = 5

*.gnb.mobility.initialX = 500m
*.gnb.mobility.initialY = 500m
*.ue[*].macCellId = 1
*.ue[*].masterId = 1
*.ue[*].nrMacCellId = 1
*.ue[*].nrMasterId = 1
*.ue[*].mobility.typename = "LinearMobility"
*.ue[*].mobility.initialX = uniform(100m, 900m)
*.ue[*].mobility.initialY = uniform(100m, 900m)
*.ue[*].mobility.initialMovementHeading = uniform(0deg, 360deg)

*.ue[*].numApps = 1
*.server.numApps = 1
*.ue[*].app[*].typename = "UdpVideoStreamClient"
*.ue[*].app[*].serverAddress = "server"
*.ue[*].app[*].localPort = 9999
*.ue[*].app[*].serverPort = 3088
*.ue[*].app[*].startTime = uniform(0s, 5s)
*.server.app[*].typename = "UdpVideoStreamServer"
*.server.app[*].localPort = 3088
*.server.app[*].videoSize = 1000MiB
*.server.app[*].packetLen = 1000B

**.nrChannelModel[*].measuredSinrDl:vector.vector-recording = true
**.nrChannelModel[*].distance:vector.vector-recording = true
**.nrPhy.averageCqiDl:vector.vector-recording = true
**.nrRlc.um.rlcThroughputDl:vector.vector-recording = true
**.nrRlc.um.rlcDelayDl:vector.vector-recording = true
**.nrRlc.um.rlcPacketLossDl:vector.vector-recording = true
**.nrMac.harqErrorRateDl:vector.vector-recording = true
**.gnb.cellularNic.mac.avgServedBlocksDl:vector.vector-recording = true
**.vector-recording = false
**.scalar-recording = false
"""
out, n = [HEAD], 0
for u in UES:
    for m, speed in MOB.items():
        for t, iv0 in TRAF.items():
            iv = f"{u * 0.2:g}ms" if t == "overload" else iv0
            base = f"n{u}_{m}_{t}"
            variants = ["baseline"] + (list(ACT) if STRESS(u, m, t) else [])
            for v in variants:
                ues = max(1, round(0.6 * u)) if v == "load_reduce" else u
                lines = [f"\n[Config {base}__{v}]", f"description = {u} UEs, {m}, {t} traffic, variant {v}",
                         f"*.numUe = {ues}", f"*.ue[*].mobility.speed = {speed}",
                         f"*.server.app[*].sendInterval = {iv}"]
                lines += [f"{k} = {val}" for k, val in ACT.get(v, {}).items()]
                out.append("\n".join(lines)); n += 1
open("omnetpp.ini", "w").write("\n".join(out) + "\n")
print(f"omnetpp.ini written: {n} configs x 3 repetitions = {3 * n} runs")

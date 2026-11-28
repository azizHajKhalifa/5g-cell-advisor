import os, re, subprocess, sys, glob
import numpy as np, pandas as pd

BIN = 0.5
OFFERED = {"low": 50000, "high": 400000}
SPEED = {"static": 0, "pedestrian": 1.5, "vehicular": 15}
ACTION = {"baseline": "", "power_up": "+6dB", "sched_change": "PF", "load_reduce": "60%UEs"}
VECS = {"sinr": "measuredSinrDl", "distance": "distance", "cqi": "averageCqiDl", "thr": "rlcThroughputDl",
        "delay": "rlcDelayDl", "loss": "rlcPacketLossDl", "harq": "harqErrorRateDl"}

def series(df, name):
    out = {}
    d = df[(df.type == "vector") & df.name.str.startswith(name + ":")]
    for _, r in d.iterrows():
        m = re.search(r"ue\[(\d+)\]", r.module)
        if not m or (name in ("measuredSinrDl", "distance") and "nrChannelModel" not in r.module): continue
        out[int(m.group(1))] = (np.array(str(r.vectime).split(), float), np.array(str(r.vecvalue).split(), float))
    return out

def process(csv_path, config, rep):
    df = pd.read_csv(csv_path)
    m = re.match(r"n(\d+)_(\w+?)_(low|high|overload)__(\w+)$", config)
    ues, mob, traf, variant = int(m.group(1)), m.group(2), m.group(3), m.group(4)
    S = {k: series(df, v) for k, v in VECS.items()}
    tmax = max(t.max() for t, _ in S["thr"].values())
    nbins = int(tmax // BIN)
    g = df[(df.type == "vector") & df.name.str.startswith("avgServedBlocksDl:") & df.module.str.contains("gnb")]
    cell = None
    if len(g):
        t = np.array(str(g.iloc[0].vectime).split(), float); x = np.array(str(g.iloc[0].vecvalue).split(), float)
        cell = pd.Series(x).groupby((t // BIN).astype(int)).mean().reindex(range(nbins)).ffill()
    n_active = len(S["thr"]); rows = []
    for ue in sorted(S["thr"]):
        cols = {}
        for k in VECS:
            if ue in S[k]:
                t, x = S[k][ue]
                cols[k] = pd.Series(x).groupby((t // BIN).astype(int)).mean().reindex(range(nbins))
            else: cols[k] = pd.Series(np.nan, index=range(nbins))
        d = pd.DataFrame(cols)
        first = d["thr"].first_valid_index()
        if first is None: continue
        d = d.loc[first:].copy()
        d["thr"] = d["thr"].fillna(0)
        d["no_data"] = d[["delay", "sinr"]].isna().any(axis=1).astype(int)
        d[["sinr", "distance", "cqi", "delay", "loss", "harq"]] = d[["sinr", "distance", "cqi", "delay", "loss", "harq"]].ffill()
        d["timestamp"] = d.index * BIN
        d["t_since_join"] = (d.index - first) * BIN
        d["ue_id"] = ue
        d["served_blocks"] = cell.reindex(d.index).values if cell is not None else np.nan
        rows.append(d)
    out = pd.concat(rows)
    out = out.rename(columns={"thr": "throughput_Bps", "delay": "delay_s", "loss": "pkt_loss", "harq": "harq_err"})
    out["config_id"] = f"n{ues}_{mob}_{traf}"; out["seed"] = rep
    out["pair_id"] = f"{out['config_id'].iloc[0]}_s{rep}"; out["variant"] = variant
    out["action_value"] = ACTION[variant]; out["num_ues"] = ues; out["active_ues"] = n_active
    out["mobility"] = mob; out["traffic"] = traf; out["speed_mps"] = SPEED[mob]; out["offered_Bps"] = 5000000 // ues if traf == "overload" else OFFERED[traf]
    return out

COLS = ["timestamp", "t_since_join", "config_id", "seed", "pair_id", "variant", "action_value", "ue_id", "num_ues",
        "active_ues", "mobility", "traffic", "speed_mps", "offered_Bps", "throughput_Bps", "delay_s", "sinr", "cqi",
        "distance", "pkt_loss", "harq_err", "served_blocks", "no_data"]

if __name__ == "__main__":
    outfile = sys.argv[1] if len(sys.argv) > 1 else "kpis.csv"
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    parts = []
    for vec in sorted(glob.glob("results/*/*.vec")):
        config, rep = vec.split("/")[1], int(os.path.basename(vec)[:-4])
        if only not in config: continue
        tmp = "tmp_export.csv"
        subprocess.run(["opp_scavetool", "export", "-F", "CSV-R", "-o", tmp, vec], check=True, capture_output=True)
        parts.append(process(tmp, config, rep)); print("exported", config, rep, len(parts[-1]), "rows", flush=True)
        os.remove(tmp)
    res = pd.concat(parts)[COLS]
    res.round(5).to_csv(outfile, index=False)
    print(f"{outfile}: {len(res):,} rows, {res.pair_id.nunique()} pairs, variants: {res.variant.value_counts().to_dict()}")

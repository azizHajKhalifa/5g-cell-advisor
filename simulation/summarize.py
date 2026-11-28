import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
warm = float(sys.argv[2]) if len(sys.argv) > 2 else 15
d = d[d.t_since_join >= warm].copy()
d["thr_pct"] = d.throughput_Bps / d.offered_Bps * 100
d["below80"] = (d.thr_pct < 80) * 100
d["delay_gt1s"] = (d.delay_s > 1) * 100
d["cell_load"] = d.served_blocks / 50 * 100
d["degraded"] = ((d.thr_pct < 80) | (d.delay_s > 1)) * 100
grp = d.groupby("config_id")
g = grp[["thr_pct", "below80", "delay_gt1s", "degraded", "sinr", "cell_load"]].mean()
g["sinr_min"] = grp["sinr"].min()
g["rows"] = grp.size()
g["ues"] = grp["num_ues"].first()
print(f"after discarding the first {warm:.0f} s since join; below80, delay_gt1s, degraded, cell_load are % of rows")
print(g[["ues", "rows", "thr_pct", "below80", "delay_gt1s", "degraded", "sinr", "sinr_min", "cell_load"]].round(1).to_string())
print(f"overall degraded (throughput under 80 percent of demand, or delay over 1 s): {d.degraded.mean():.1f}% of rows")

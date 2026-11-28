import sys, pandas as pd, numpy as np
d = pd.read_csv(sys.argv[1])
runs = d.groupby(["config_id", "variant", "seed"]).size().reset_index(name="rows")
print(f"rows: {len(d):,} | runs: {len(runs)} (expected 108) | rows per run: min {runs.rows.min()}, max {runs.rows.max()}")
print("runs per variant:", runs.variant.value_counts().to_dict(), "(expected baseline 54, others 18)")
ov = runs[runs.config_id.str.endswith("overload")]
base = set(zip(ov[ov.variant == "baseline"].config_id, ov[ov.variant == "baseline"].seed))
bad = [(c, v, s) for c, v, s in zip(ov.config_id, ov.variant, ov.seed) if (c, s) not in base]
print("overload runs without a matching baseline:", bad if bad else "none")
need = ov[ov.variant != "baseline"].groupby(["config_id", "seed"]).variant.nunique()
print("overload pairs with all 3 variants:", int((need == 3).sum()), "of", len(need))
print("\nempty share per column (%):")
e = (d.isna().mean() * 100).round(2); e = e[e > 0]; print(e.to_string() if len(e) else "none")
print("\nvalue ranges:")
cols = ["throughput_Bps", "delay_s", "sinr", "cqi", "distance", "pkt_loss", "harq_err", "served_blocks"]
print(d[cols].agg(["min", "mean", "max"]).T.round(2).to_string())
print("rows flagged no_data (%):", round(d.no_data.mean() * 100, 1))
w = d[d.t_since_join >= 15].copy()
w["thr_pct"] = w.throughput_Bps / w.offered_Bps * 100
w["degraded"] = ((w.thr_pct < 80) | (w.delay_s > 1)) * 100
b = w[w.variant == "baseline"]
print(f"\nbaseline runs, after 15 s warm-up: {b.degraded.mean():.1f}% of rows degraded overall")
print("by traffic level (%):", b.groupby("traffic").degraded.mean().round(1).to_dict())
print("by number of UEs (%):", b.groupby("num_ues").degraded.mean().round(1).to_dict())
o = w[w.config_id.str.endswith("overload")]
order = ["baseline", "power_up", "sched_change", "load_reduce"]
def tab(x, title):
    x = x.unstack(); x = x[[c for c in order if c in x.columns]]
    print("\n" + title + " (overload scenarios, mean of 3 seeds)"); print(x.round(1).to_string())
tab(o.groupby(["config_id", "variant"]).degraded.mean(), "degraded rows %")
tab(o.groupby(["config_id", "variant"]).thr_pct.mean(), "mean throughput, % of demand")
u = o.groupby(["config_id", "variant", "seed", "ue_id"]).thr_pct.mean().reset_index()
worst = u.groupby(["config_id", "variant", "seed"]).thr_pct.min().reset_index()
tab(worst.groupby(["config_id", "variant"]).thr_pct.mean(), "worst-served UE, % of demand")

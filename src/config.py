BIN = 0.5
H, W = 10, 10                 # horizon 10 steps = 5 s, window 10 steps = 5 s
WARMUP_S = 15.0               # t_since_join in SECONDS
T_DEC, WIN = 20.0, 10.0       # decision time and look-back window (s)
KEY = ["pair_id", "variant", "ue_id"]

ACTIONS = ["no_action", "power_up", "sched_change", "load_reduce"]
VARIANT_OF = {"no_action": "baseline", "power_up": "power_up",
              "sched_change": "sched_change", "load_reduce": "load_reduce"}
LAMBDAS = [0, 5, 10, 15, 20]

RAW = ["sinr_c", "cqi", "distance", "thr_pct", "delay_c", "harq_err", "pkt_loss", "served_blocks", "no_data"]
DSP = ["sinr_lp", "cqi_lp", "sinr_hf", "sinr_slope", "cqi_slope", "dist_slope", "sinr_std", "hf_std",
       "thr_mean", "thr_std", "delay_mean", "harq_mean", "sinr_ac1", "trend_to_fading_db", "hf_share", "log_power"]
CTX = ["num_ues", "speed_mps", "offered_Bps"]

# advisor-state column groups (for ablation)
GROUPS = {
    "radio": ["sinr_med", "cqi_med"],
    "load_qoe": ["cell_load", "thr_pct_mean", "worst_ue", "spread", "delay_med", "loss", "harq",
                 "risk_mean", "risk_max", "frac_degraded_now"],
    "variability": ["sinr_std", "sinr_ac1", "dist_slope_abs"],
}
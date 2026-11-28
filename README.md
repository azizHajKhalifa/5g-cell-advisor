# 5G Cell Performance Advisor

A prototype for early warning and action advice on a single 5G cell, built on a Simu5G dataset (108 runs, 60 s each, 0.5 s grid).

**Live dashboard:** https://5g-cell-advisor.streamlit.app
## What was implemented

- **Early-warning predictor.** Predicts whether a UE on a healthy baseline run will become degraded (throughput under 80% of offered load, or delay over 1 s) within the next 5 s. It uses causal features only and leave-one-seed-out evaluation. Pooled average precision is 0.76 (95% CI 0.70-0.82) against a 6.4% base rate, compared with 0.10-0.13 for single-feature baselines and 0.72 for logistic regression.
- **Advisor evaluation.** At t = 20 s, an advisor picks one of `no_action`, `power_up`, `sched_change` or `load_reduce`. Each choice is scored against the recorded outcome of the matching action run, with utility = demand met - lambda x [power_up], for lambda in {0, 5, 10, 15, 20}. Compared advisors: physics-based rules, one LLM call (`openai/gpt-oss-120b` via Groq, temperature 0, cached replies), always-power_up, always-no_action, random and an oracle. `load_reduce` is scored strictly (disconnected UEs count as unserved). An optimistic "offload" scoring is reported separately in the CSVs and never averaged with it.
- **Ablation.** Column groups of the advisor state (radio, load/QoE, variability) are neutralized or shuffled one at a time, with a noise-column control. The rules are ablated at all lambdas, and the LLM at lambda = 10 only.
- **Dashboard.** A Streamlit app that replays the precomputed CSVs in `outputs/`, plus a static Power BI screenshot.

## Main findings

- With +6 dB power, `power_up` is the best action in all 18 pairs at lambda = 0. At lambda = 10-15 the best action varies.
- The rules perform about as well as the best constant policy. No advisor clearly beats it.
- The single-call LLM was worse than the rules at lambda = 5-15. Its replies show it chose `sched_change` for fairness and `load_reduce` as if disconnected UEs were not counted as unserved. This is one model and one prompt, so it is not a general claim about LLMs.
- LLM ablation (lambda = 10, strict scoring): adding two noise columns did not significantly change regret. Neutralizing radio or variability, or shuffling variability, lowered the LLM's regret by about 6-8 pp (intervals exclude 0), which suggests that under this prompt the model reacts to cues that mislead it. With 18 pairs, one lambda and many comparisons, this is suggestive only.
- Rules ablation: shuffling the radio or load/QoE columns raises regret by about 1-2 pp in several settings, but many intervals include 0. The variability group has no effect at the chosen thresholds.

## Dataset generation

The dataset was generated with Simu5G 1.2.1 on OMNeT++ 6.0 and INET 4.4 (Ubuntu 20.04): a single gNB with 5 or 10 UEs, 60 s runs, 3 seeds. The scripts in `simulation/` generate the configuration (`gen_ini.py`), run the sweep (`run_sweep.py`) and export the KPIs to `kpis.csv` (`export_kpis.py`). Action variants (+6 dB power, PF scheduler, 60% of UEs) are applied from t = 0. OMNeT++, INET and Simu5G are third-party tools with their own licenses, and are referenced here but not redistributed.

## Limitations

- Single cell, 3 seeds, 18 baseline/action pairs. Intervals treat pairs as exchangeable, so they are optimistic.
- Replay only. Actions were applied from t = 0 rather than at alert time, so the t = 20 s decision is a counterfactual approximation.
- The `load_reduce` pairing is approximate, because the surviving UE subset differs from baseline.
- At 25 dBm, `power_up` dominates at lambda = 0. Lambda is an assumption.
- Rule thresholds were written from physical reasoning, after seeing aggregate results.
- The LLM ablation covers lambda = 10 only. The LLM prompt (v1) did not state how disconnected UEs are counted.
- The Power BI view is a static screenshot of the strict-scoring results.

## Repository layout

    src/          features, predictor, outcomes, advisors, llm, evaluate, run_all
    tests/        causality, leakage and scoring tests
    app/          Streamlit dashboard (reads outputs/)
    outputs/      precomputed results and the LLM reply cache
    data/         kpis.csv
    simulation/   Simu5G configs and scripts used to generate the dataset
    docs/         Power BI screenshot

## Run it

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python -m pytest -q
    python -m src.run_all --no-importance
    python -m src.run_all --llm-offline
    streamlit run app/streamlit_app.py

`--llm-offline` reproduces the LLM results from the cached replies, without a key. Dropping `--no-importance` also computes feature importance (slower).

To call the LLM yourself, create a local `.env` (never commit it) with `XAI_API_KEY`, `LLM_BASE_URL` and `XAI_MODEL`. The variable is named `XAI_API_KEY` for historical reasons but holds any OpenAI-compatible key. Replies are cached in `outputs/llm_cache.json`, keyed by model and prompt, so changing either triggers new calls.

## Future work

A clearer prompt (v2) stating the objective and that disconnected UEs count as unserved, reported next to v1; the LLM ablation at all lambdas; a bounded tool-using advisor with read-only KPI queries, first over replay and later backed by a live KPI feed in a Simu5G/VM environment. None of this is implemented here.

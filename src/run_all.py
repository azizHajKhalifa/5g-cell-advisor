import argparse
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(override=True)
import numpy as np, pandas as pd
from .features import load_kpis, add_causal_features, add_target, candidate_set
from .predictor import run_predictor
from .outcomes import outcome_table
from .advisors import build_state, advise_rules, advise_always, advise_random, rule_action
from .evaluate import evaluate_all, ablation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kpis.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--llm", action="store_true", help="include the LLM advisor (needs cache or XAI_API_KEY + XAI_MODEL)")
    ap.add_argument("--llm-offline", action="store_true", help="cache only, never call the API")
    ap.add_argument("--llm-ablation", action="store_true")
    ap.add_argument("--no-importance", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    d = add_target(add_causal_features(load_kpis(a.data)))
    C = candidate_set(d)
    print(f"{len(C)} candidate rows | positive rate {C.label.mean():.3f}")
    oof = run_predictor(C, out, importance=not a.no_importance)

    res = outcome_table(d); res.round(4).to_csv(out / "outcomes.csv", index=False)
    state = build_state(d, oof)
    rng = np.random.default_rng(0)
    state["noise_1"] = rng.normal(size=len(state)); state["noise_2"] = rng.normal(size=len(state))
    state.reset_index().round(4).to_csv(out / "state.csv", index=False)

    advisors = {"rules": advise_rules, "always_power_up": advise_always("power_up"),
                "always_no_action": advise_always("no_action"), "random_draw": advise_random()}
    llm = None
    if a.llm or a.llm_offline:
        from .llm import LLMAdvisor
        llm = LLMAdvisor(fallback=rule_action, cache_path=out / "llm_cache.json", offline=a.llm_offline)
        advisors["llm"] = llm

    # random_draw is only for the choices table; evaluate_all scores 'random' as an exact expectation
    summ, choices = evaluate_all(res, state, advisors)
    summ = summ[summ.advisor != "random_draw"]
    summ.round(4).to_csv(out / "advisor_summary.csv", index=False)
    choices.to_csv(out / "choices.csv", index=False)

    abl = ablation(res, state, {"rules": advise_rules})
    if llm is not None and a.llm_ablation:
        abl = pd.concat([abl, ablation(res, state, {"llm": llm}, lambdas=[10])], ignore_index=True)
    abl.round(4).to_csv(out / "ablation.csv", index=False)

    print(summ[summ.lr_mode == "strict"].pivot(index="advisor", columns="lam", values="mean_regret").round(2).to_string())
    if llm is not None:
        print("LLM fallbacks:", int((choices[choices.advisor == "llm"].source == "fallback").sum()))


if __name__ == "__main__":
    main()
import hashlib, json, os, re, time
from pathlib import Path
import pandas as pd
from .config import ACTIONS, GROUPS

SYSTEM = """You are an advisor for a single-cell 5G gNB. At a decision time you receive a summary of the last 10 s \
and have to choose one action. Utility = average demand met (%) over the following 40 s, minus the stated \
power cost if you choose power_up.
Actions:
- no_action: change nothing.
- power_up: raise gNB transmit power by 6 dB (25 -> 31 dBm). Costs the stated number of points.
- sched_change: switch the downlink scheduler from MaxC/I to Proportional Fair.
- load_reduce: disconnect 40% of UEs (round(0.6*N) remain).
Reply with one JSON object: {"action": "<no_action|power_up|sched_change|load_reduce>", "reason": "<max 30 words>"}"""

UNITS = {"sinr_med": "dB", "cqi_med": "CQI", "cell_load": "fraction", "thr_pct_mean": "% of offered",
         "worst_ue": "% of offered", "spread": "pp std across UEs", "delay_med": "s", "loss": "fraction",
         "harq": "fraction", "risk_mean": "0-1 score", "risk_max": "0-1 score", "frac_degraded_now": "fraction",
         "sinr_std": "dB", "sinr_ac1": "autocorr", "dist_slope_abs": "m/s", "n_active": "UEs"}


def make_prompt(r, lam, include_noise=False):
    fields = [c for cols in GROUPS.values() for c in cols] + ["n_active"]
    if include_noise:
        fields += [c for c in r.index if str(c).startswith("noise_")]
    lines = [f"- {c}: {round(float(r[c]), 3)} ({UNITS.get(c, 'a.u.')})" for c in fields]
    return f"Power cost if you choose power_up: {lam} points.\nState (window 10-20 s):\n" + "\n".join(lines)


def parse_action(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None, None
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, None
    a = j.get("action")
    return (a, str(j.get("reason", ""))[:300]) if a in ACTIONS else (None, None)


class LLMAdvisor:
    """LLM via an OpenAI-compatible API (Groq, openai/gpt-oss-120b)."""

    def __init__(self, fallback, cache_path="outputs/llm_cache.json", model=None, offline=False):
        self.fallback, self.offline, self.include_noise = fallback, offline, False
        self.cache_path = Path(cache_path)
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.model = model or os.environ.get("XAI_MODEL")      # set from xAI docs; not hard-coded
        self.client = None
        if not offline and os.environ.get("XAI_API_KEY"):
            from openai import OpenAI
            self.client = OpenAI(api_key=os.environ["XAI_API_KEY"],
                     base_url=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"))
        self.last_meta = None

    def _raw(self, user):
        key = hashlib.sha256(json.dumps([self.model, SYSTEM, user]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]["raw"], "cache"
        if self.client is None or not self.model:
            return None, "no_client"
        for _ in range(2):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=1500, timeout=60,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
                raw = r.choices[0].message.content or ""
                self.cache[key] = {"raw": raw, "model": self.model}
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache, indent=1))
                return raw, "api"
            except Exception:
                time.sleep(2)
        return None, "api_error"

    def __call__(self, state, lam):
        acts, meta = [], []
        for idx, r in state.iterrows():
            raw, src = self._raw(make_prompt(r, lam, self.include_noise))
            a, reason = parse_action(raw) if raw else (None, None)
            if a is None:
                a, reason, src = self.fallback(r, lam), f"fallback after {src}", "fallback"
            acts.append(a); meta.append({"source": src, "reason": reason, "raw": raw})
        self.last_meta = pd.DataFrame(meta, index=state.index)
        return pd.Series(acts, index=state.index)
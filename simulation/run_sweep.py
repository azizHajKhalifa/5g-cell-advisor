import os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
only = sys.argv[2] if len(sys.argv) > 2 else ""
configs = re.findall(r"^\[Config (\S+)\]", open("omnetpp.ini").read(), re.M)
jobs = [(c, r) for c in configs if only in c for r in range(3)]

def run(job):
    c, r = job
    if os.path.exists(f"results/{c}/{r}.sca"): return c, r, 0.0, "skipped"
    t = time.time()
    p = subprocess.run(["simu5g", "-u", "Cmdenv", "-c", c, "-r", str(r)], capture_output=True, text=True)
    ok = p.returncode == 0
    return c, r, round(time.time() - t, 1), "ok" if ok else "FAIL " + (p.stdout + p.stderr)[-400:]

t0 = time.time()
with ThreadPoolExecutor(N) as ex, open("sweep_log.csv", "a") as log:
    for c, r, secs, status in ex.map(run, jobs):
        print(f"{c} rep{r}: {secs}s {status[:200]}", flush=True)
        log.write(f"{c},{r},{secs},{status[:80].strip()}\n"); log.flush()
print(f"done: {len(jobs)} jobs in {time.time() - t0:.0f}s")

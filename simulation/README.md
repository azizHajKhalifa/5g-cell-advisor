# Regenerating the dataset

Environment: Simu5G 1.2.1, OMNeT++ 6.0, INET 4.4.0 (Ubuntu 20.04, Python 3.8). See ENVIRONMENT.txt.
Run everything from the Simu5G simulation folder that contains demo.xml.

1. `python gen_ini.py`: writes omnetpp.ini (36 configs x 3 repetitions = 108 runs)
2. `python run_sweep.py 4`: runs all configs with 4 parallel workers, results in results/<config>/<rep>.vec
3. `python export_kpis.py kpis.csv`: exports vectors with opp_scavetool and builds the 0.5 s KPI table
4. `python validate.py kpis.csv`: checks run counts, pairing, ranges
5. `python summarize.py kpis.csv` / `python compare.py kpis.csv`: quick summaries

Design: 2 UE counts (5, 10) x 3 mobility (static, pedestrian, vehicular) x 3 traffic (low, high, overload).
Action variants (power_up, sched_change, load_reduce) exist only for overload scenarios.
Actions are applied from t = 0.
`demo.xml` configures INET's IPv4 network configurator (all hosts get 10.x.x.x/24 addresses).
It must be in the same folder as `omnetpp.ini`.
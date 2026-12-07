
import os, sys, time, json
sys.path.insert(0, os.environ["STARTER"]); os.chdir(os.environ["STARTER"])
from starter.task1_factorization import train_df_thc_qaggle as T
R, B, C, E = (int(x) for x in sys.argv[1:5]); out = sys.argv[5]
t0 = time.time()
params, values = T.train_df_thc(os.environ["FCIDUMP"], -22140.27335, rank=R, bases=B, copies=C, epochs=E,
                                lr=1e-3, epsilon_dfthc=0.005, rho=0.0, seed=0, print_interval=1000,
                                output_file=out)
keys = [k for k in ("epsilon_fro", "Lambda", "E_gap", "lambda_eff") if k in values]
print("FINAL", json.dumps({k: float(values[k]) for k in keys}), f"{time.time()-t0:.0f}s", flush=True)

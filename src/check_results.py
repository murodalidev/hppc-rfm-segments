# check_results.py - is the MPI output the same as the serial output?
# Run: python src/check_results.py --data data/clean
import argparse, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/clean")
a = ap.parse_args()
name = os.path.basename(a.data.rstrip("/\\"))

s = pd.read_csv(f"results/segments_{name}_serial.csv", index_col=0)
m = pd.read_csv(f"results/segments_{name}_mpi.csv", index_col=0)
cs = np.loadtxt(f"results/centroids_{name}_serial.txt")
cm = np.loadtxt(f"results/centroids_{name}_mpi.txt")

checks = {
    "same customers": s.index.equals(m.index),
    "R equal": (s["R"] == m["R"]).all(),
    "F equal": (s["F"] == m["F"]).all(),
    "M equal (1e-6)": np.allclose(s["M"], m["M"], rtol=0, atol=1e-6),
    "centroids equal (1e-8)": np.allclose(cs, cm, rtol=0, atol=1e-8),
    "clusters equal": (s["cluster"] == m["cluster"]).all(),
}
for k, v in checks.items():
    print(f"{k:25s} {'OK' if v else 'DIFFERENT'}")
print("RESULT:", "SERIAL == MPI" if all(checks.values()) else "NOT EQUAL")
sys.exit(0 if all(checks.values()) else 1)

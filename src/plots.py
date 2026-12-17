# plots.py - segment profile, elbow plot and scaling plot.
# Run after the pipeline: python src/plots.py --data data/clean
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rfm as R
import kmeans as K

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/clean")
ap.add_argument("--csv", default="results/timings.csv")
ap.add_argument("--tag", default="scaling", help="rows of timings.csv used for the scaling plot")
a = ap.parse_args()
name = os.path.basename(a.data.rstrip("/\\"))
os.makedirs("figures", exist_ok=True)

# 1. segment profile (real units)
seg = pd.read_csv(f"results/segments_{name}_serial.csv", index_col=0)
prof = seg.groupby("cluster").agg(customers=("R", "size"), R_days=("R", "mean"),
                                  F_invoices=("F", "mean"), M_money=("M", "mean")).round(1)
prof["share_%"] = (100 * prof.customers / prof.customers.sum()).round(1)
prof.to_csv(f"results/segment_profile_{name}.csv")
print(prof.to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, g in seg.groupby("cluster"):
    ax[0].scatter(g["R"], g["M"], s=4, alpha=0.4, label=f"cluster {k}")
ax[0].set_yscale("log"); ax[0].set_xlabel("R: days since last purchase"); ax[0].set_ylabel("M: money spent (GBP, log)")
ax[0].set_title("Customers by segment"); ax[0].legend(markerscale=4)
ax[1].bar(prof.index.astype(str), prof["customers"])
ax[1].set_xlabel("cluster"); ax[1].set_ylabel("customers"); ax[1].set_title("Segment sizes")
fig.tight_layout(); fig.savefig(f"figures/segments_{name}.png", dpi=150); plt.close(fig)

# 2. elbow: how the error falls with K
x = R.features(seg[["R", "F", "M"]])
ks, wcss = range(2, 9), []
for k in ks:
    c, lab, _ = K.serial_kmeans(x, K.init_plus_plus(x, k))
    wcss.append(((x - c[lab]) ** 2).sum())
plt.figure(figsize=(5, 3.6)); plt.plot(list(ks), wcss, "o-")
plt.xlabel("K"); plt.ylabel("WCSS"); plt.title("Elbow method"); plt.grid(alpha=0.3)
plt.savefig(f"figures/elbow_{name}.png", dpi=150, bbox_inches="tight"); plt.close()

# 3. scaling (best of the repeats for each P)
if os.path.exists(a.csv):
    t = pd.read_csv(a.csv)
    t = t[(t["tag"] == a.tag) & (t["mode"] == "mpi")]
    if len(t):
        best = t.loc[t.groupby("P")["t_total"].idxmin()].sort_values("P")
        T1 = best["t_total"].iloc[0]
        best["S"] = (T1 / best["t_total"]).round(2)
        best["E"] = (best["S"] / best["P"]).round(2)
        best.to_csv("results/scaling_summary.csv", index=False)
        print(best[["date", "P", "t_read", "t_rfm", "t_kmeans", "t_comm", "t_total", "S", "E"]].to_string(index=False))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].plot(best.P, best.S, "o-", label="measured"); ax[0].plot(best.P, best.P, "--", label="ideal")
        ax[0].set_xlabel("processes P"); ax[0].set_ylabel("speed-up S"); ax[0].set_title("Strong scaling"); ax[0].legend()
        b = np.zeros(len(best))
        for col in ["t_read", "t_rfm", "t_kmeans"]:
            ax[1].bar(best.P.astype(str), best[col], bottom=b, label=col); b += best[col].to_numpy()
        ax[1].set_xlabel("processes P"); ax[1].set_ylabel("time (s)"); ax[1].set_title("Where the time goes"); ax[1].legend()
        fig.tight_layout(); fig.savefig("figures/scaling.png", dpi=150); plt.close(fig)
print("figures saved in figures/")

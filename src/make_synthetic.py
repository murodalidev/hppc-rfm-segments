# make_synthetic.py - make a bigger shop: copy the clean data X times with new
# customer and invoice ids and a little random noise.
# Run: python src/make_synthetic.py --times 20
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/clean")
ap.add_argument("--times", type=int, default=20)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
out_dir = f"data/synth_x{a.times}"

c = {k: np.load(os.path.join(a.src, k + ".npy")) for k in ["customer", "invoice", "day", "amount"]}
rng = np.random.default_rng(a.seed)
first, last = c["day"].min(), c["day"].max()
cust_step = int(c["customer"].max()) + 1
inv_step = int(c["invoice"].max()) + 1

parts = {k: [] for k in c}
for i in range(a.times):
    # one shift per invoice, so all rows of an invoice keep the same day
    u, idx = np.unique(c["invoice"], return_inverse=True)
    shift = rng.integers(-15, 16, len(u))[idx]
    parts["customer"].append(c["customer"] + i * cust_step)
    parts["invoice"].append(c["invoice"] + i * inv_step)
    parts["day"].append(np.clip(c["day"] + shift, first, last).astype(np.int32))
    parts["amount"].append(c["amount"] * rng.lognormal(0.0, 0.1, len(c["amount"])))

os.makedirs(out_dir, exist_ok=True)
for k, v in parts.items():
    np.save(os.path.join(out_dir, k + ".npy"), np.concatenate(v))   # copies follow each other, invoices stay sorted
print(f"{a.times} copies -> {out_dir}/, rows = {sum(len(x) for x in parts['day'])}")

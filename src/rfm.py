# rfm.py - RFM features per customer.
# R = days since last purchase, F = number of invoices, M = money spent.
import numpy as np
import pandas as pd

COLS = ["customer", "invoice", "day", "amount"]


def load(folder, start=0, stop=None):
    """Read rows start..stop of the .npy columns (memory map: only these rows are read)."""
    cols = {k: np.load(f"{folder}/{k}.npy", mmap_mode="r") for k in COLS}
    stop = len(cols["day"]) if stop is None else stop
    return {k: np.array(v[start:stop]) for k, v in cols.items()}


def partial_rfm(c):
    """Local group-by: per customer last day, number of invoices, money."""
    df = pd.DataFrame(c)
    g = df.groupby("customer")
    return pd.DataFrame({"last_day": g["day"].max(),
                         "n_inv": g["invoice"].nunique(),
                         "money": g["amount"].sum()})


def finish_rfm(part, ref_day):
    """Turn the combined table into R, F, M (sorted by customer id)."""
    part = part.sort_index()
    return pd.DataFrame({"R": ref_day - part["last_day"],
                         "F": part["n_inv"],
                         "M": part["money"]}, index=part.index)


def serial_rfm(folder):
    c = load(folder)
    ref_day = int(c["day"].max()) + 1           # one day after the last purchase
    return finish_rfm(partial_rfm(c), ref_day)


def row_ranges(folder, size):
    """Split rows into `size` parts; a cut never falls inside an invoice."""
    inv = np.load(f"{folder}/invoice.npy", mmap_mode="r")
    n = len(inv)
    cuts = [0]
    for r in range(1, size):
        k = r * n // size
        while 0 < k < n and inv[k] == inv[k - 1]:   # move the cut to the next invoice
            k += 1
        cuts.append(max(k, cuts[-1]))
    cuts.append(n)
    return [(cuts[r], cuts[r + 1]) for r in range(size)]


def features(rfm):
    """log scale (money and counts are very skewed), then z-score."""
    x = np.log1p(rfm[["R", "F", "M"]].to_numpy(dtype=np.float64))
    # C order (row by row) is needed: Scatterv sends the raw memory
    return np.ascontiguousarray((x - x.mean(0)) / x.std(0))

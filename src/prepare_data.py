# prepare_data.py - read the Excel file once, clean it, save fast .npy columns.
# Run: python src/prepare_data.py
import argparse, os, time
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--xlsx", default="data/online_retail_II.xlsx")
ap.add_argument("--out", default="data/clean")
a = ap.parse_args()

t0 = time.time()
sheets = pd.read_excel(a.xlsx, sheet_name=None)      # two sheets: 2009-2010 and 2010-2011
df = pd.concat(sheets.values(), ignore_index=True)
n_raw = len(df)
print(f"read {n_raw} rows in {time.time() - t0:.1f} s")

# cleaning rules
df = df.dropna(subset=["Customer ID"])               # no customer -> no RFM
inv = df["Invoice"].astype(str)
df = df[~inv.str.startswith("C")]                    # cancelled invoices
df = df[df["Invoice"].astype(str).str.isdigit()]     # other special invoices (A...)
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]    # returns and free items
df = df.drop_duplicates()                            # the two sheets overlap in Dec 2010

out = pd.DataFrame({
    "customer": df["Customer ID"].astype(np.int64),
    "invoice": df["Invoice"].astype(np.int64),
    "day": (df["InvoiceDate"].dt.normalize() - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32),
    "amount": (df["Quantity"] * df["Price"]).astype(np.float64),
})
out = out.sort_values(["invoice", "customer"], kind="stable")   # rows of one invoice stay together

os.makedirs(a.out, exist_ok=True)
for col in out.columns:
    np.save(os.path.join(a.out, col + ".npy"), out[col].to_numpy())
print(f"kept {len(out)} of {n_raw} rows, {out.customer.nunique()} customers, "
      f"{out.invoice.nunique()} invoices -> {a.out}/")

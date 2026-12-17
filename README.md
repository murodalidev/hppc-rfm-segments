# Customer segments for an online shop (HPPC 2026, topic 2)

We group the customers of a UK online shop by how they buy, with RFM features and k-means.
We do it with a serial program and with an MPI program, check that both give the same result,
and measure the speed-up on a 20 times bigger copy of the shop.

- **R** (recency): days since the last purchase
- **F** (frequency): number of invoices
- **M** (monetary): money spent (GBP)

## Data

UCI Online Retail II (dataset 502): <https://archive.ics.uci.edu/dataset/502/online+retail+ii>
(Chen, D. (2012), license CC BY 4.0). The file `data/online_retail_II.xlsx` (46 MB) is included in
the repository, so nothing has to be downloaded. The cleaned and the synthetic data (`data/clean/`,
`data/synth_x20/`) are made by the scripts on the first run and are not in the repository.

## Pipeline

```mermaid
flowchart LR
    A[online_retail_II.xlsx] --> B[prepare_data.py<br/>clean, save .npy]
    B --> C[make_synthetic.py<br/>20 x bigger shop]
    B --> D[pipeline.py]
    C --> D
    D --> E[RFM: each rank reads its rows,<br/>local group-by, gather to rank 0]
    E --> F[features: log + z-score]
    F --> G[k-means: Scatterv points,<br/>Allreduce of sums each step]
    G --> H[results/*.csv, timings.csv]
    H --> I[check_results.py<br/>serial == MPI]
    H --> J[plots.py<br/>segments, elbow, scaling]
```

| Step | Serial | Parallel (MPI) |
|---|---|---|
| Read | all rows | each rank reads its own rows (cuts only between invoices) |
| RFM | pandas group-by | local group-by, `gather`, combine on rank 0 |
| k-means | NumPy | points split with `Scatterv`, sums added with `Allreduce` (as in Lab 2) |
| Compare | scikit-learn `KMeans` with the same start | checksum of the centroids |

## Install

1. Install Miniconda or Miniforge (<https://github.com/conda-forge/miniforge>).
2. Get the code:
   ```
   git clone https://github.com/murodalidev/hppc-rfm-segments.git
   cd hppc-rfm-segments
   ```
3. Make the environment and turn it on:
   ```
   conda env create -f environment.yml          # Windows (MS-MPI)
   conda env create -f environment-linux.yml    # Linux / macOS (MPICH)
   conda activate hppc-rfm
   ```
4. Check MPI: `mpiexec -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank())"`
   must print 0 and 1.

## Run (one command)

Windows: `run_all.bat`  Linux / macOS: `./run_all.sh`

The first run makes `data/clean/` (about 1 minute, reading the Excel file) and `data/synth_x20/`;
later runs reuse them.

Single steps:
```
python src/prepare_data.py                        # xlsx -> data/clean/ (once, about 40 s)
python src/make_synthetic.py --times 20           # -> data/synth_x20/ (15.6 M rows)
python src/pipeline.py --mode serial --data data/clean --sklearn
mpiexec -n 4 python src/pipeline.py --mode mpi --data data/clean
python src/check_results.py --data data/clean     # prints SERIAL == MPI
python src/plots.py --data data/clean
```
Every run adds one line to `results/timings.csv` (date, user, computer, mode, P, rows, customers, K,
iterations, checksum, t_read, t_rfm, t_kmeans, t_comm, t_total).

## Results

Laptop: Intel Core i9-12900H (14 cores), 16 GB RAM, Windows 11, MS-MPI. All numbers come from `results/timings.csv`.

| Data | Rows | Customers |
|---|---|---|
| real (clean) | 779 425 | 5 878 |
| synthetic x20 | 15 588 500 | 117 560 |

**Correctness.** Serial, MPI (P = 1, 2, 4) and scikit-learn give the same centroids
(checksum `f9e3ce9363` on real data, `5fa8119e47` on synthetic data); `check_results.py` prints `SERIAL == MPI`.

**Segments (real data, K = 4):**

| Cluster | Share | R (days) | F (invoices) | M (GBP) | Meaning |
|---|---|---|---|---|---|
| 3 | 20 % | 28 | 19.2 | 10 700 | best, loyal customers |
| 2 | 22 % | 29 | 3.0 | 849 | new or promising |
| 0 | 25 % | 231 | 5.1 | 1 951 | at risk |
| 1 | 33 % | 397 | 1.4 | 318 | lost |

**Strong scaling (synthetic x20, best of 3 runs):**

| P | t_read | t_rfm | t_kmeans | t_comm | T (s) | Speed-up | Efficiency |
|---|---|---|---|---|---|---|---|
| 1 | 0.207 | 0.699 | 0.583 | 0.005 | 1.488 | 1.00 | 1.00 |
| 2 | 0.121 | 0.372 | 0.332 | 0.049 | 0.808 | 1.84 | 0.92 |
| 4 | 0.068 | 0.240 | 0.206 | 0.054 | 0.493 | 3.02 | 0.76 |

Reading, RFM and k-means all get faster with P. The efficiency falls because the combine
step on rank 0 (gather of the partial tables and the final group-by) and the communication do not
get smaller. scikit-learn k-means takes 0.04 s after warm-up (compiled code and threads) against
0.58 s for our NumPy version, so in a real job the library is faster for the k-means step; our
version shows how the work is split.

## Contribution

| Member | Student ID | Work |
|---|---|---|
| Murodali Narzullayev | MDS 1013 | MPI k-means (`kmeans.py`, k-means part of `pipeline.py`), scikit-learn comparison, scaling test and `timings.csv` |
| Moxinur Abduraximova | MDS 1039 | data cleaning (`prepare_data.py`), serial and parallel RFM (`rfm.py`), check of serial vs MPI results (`check_results.py`) |
| Umidjon Shoniyozov | MDS 1031 | synthetic bigger shop (`make_synthetic.py`), plots and segment analysis (`plots.py`), README and slides |

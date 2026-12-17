# pipeline.py - RFM features + k-means customer segments, serial or with MPI.
# Serial: python src/pipeline.py --mode serial --data data/clean
# MPI:    mpiexec -n 4 python src/pipeline.py --mode mpi --data data/clean
import argparse, csv, datetime, getpass, os, socket, time
import numpy as np
import pandas as pd
import rfm as R
import kmeans as K

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["serial", "mpi"], default="mpi")
ap.add_argument("--data", default="data/clean")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--sklearn", action="store_true", help="also run scikit-learn and compare")
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--csv", default="results/timings.csv")
ap.add_argument("--tag", default="")
a = ap.parse_args()
name = os.path.basename(a.data.rstrip("/\\"))
os.makedirs("results", exist_ok=True)


def save(rfm, label, c, mode):
    out = rfm.copy()
    out["cluster"] = label
    out.to_csv(f"results/segments_{name}_{mode}.csv")
    np.savetxt(f"results/centroids_{name}_{mode}.txt", c, fmt="%.10f")


def log_row(row):
    row = dict(date=datetime.datetime.now().isoformat(timespec="seconds"),
               user=getpass.getuser(), host=socket.gethostname(), tag=a.tag, **row)
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(", ".join(f"{k}={v}" for k, v in row.items()))


def run_serial():
    t0 = time.perf_counter()
    c = R.load(a.data)
    t1 = time.perf_counter()
    ref_day = int(c["day"].max()) + 1
    rfm = R.finish_rfm(R.partial_rfm(c), ref_day)
    x = R.features(rfm)
    t2 = time.perf_counter()
    c0 = K.init_plus_plus(x, a.k, a.seed)
    cen, label, it = K.serial_kmeans(x, c0)
    t3 = time.perf_counter()
    save(rfm, label, cen, "serial")
    row = dict(mode="serial", P=1, rows=len(c["day"]), customers=len(rfm), K=a.k, iters=it,
               checksum=K.checksum(cen), t_read=round(t1 - t0, 4), t_rfm=round(t2 - t1, 4),
               t_kmeans=round(t3 - t2, 4), t_comm=0.0, t_total=round(t3 - t0, 4))
    log_row(row)
    if a.sklearn:
        ts = time.perf_counter()
        sc, sl, sit = K.sklearn_kmeans(x, c0)
        ts = time.perf_counter() - ts
        same = np.allclose(np.sort(sc, 0), np.sort(cen, 0), atol=1e-6)
        print(f"scikit-learn: {ts:.4f} s, {sit} iterations, checksum {K.checksum(sc)}, "
              f"same centroids as ours: {same}")
        log_row(dict(mode="sklearn", P=1, rows=len(c["day"]), customers=len(rfm), K=a.k,
                     iters=sit, checksum=K.checksum(sc), t_read=0.0, t_rfm=0.0,
                     t_kmeans=round(ts, 4), t_comm=0.0, t_total=round(ts, 4)))


def run_mpi():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    comm.Barrier()
    t0 = MPI.Wtime()

    # 1. each rank reads its own rows (cuts only between invoices)
    start, stop = R.row_ranges(a.data, size)[rank]
    c = R.load(a.data, start, stop)
    n_rows = comm.allreduce(len(c["day"]), op=MPI.SUM)
    t1 = MPI.Wtime()

    # 2. local group-by, then combine on rank 0
    part = R.partial_rfm(c)
    ref_day = comm.allreduce(int(c["day"].max()) if len(c["day"]) else -10**9, op=MPI.MAX) + 1
    tc = MPI.Wtime()
    parts = comm.gather(part, root=0)                  # one small table per rank
    t_comm = MPI.Wtime() - tc
    rfm = x = None
    if rank == 0:
        allp = pd.concat(parts)
        g = allp.groupby(level=0)                      # a customer can be on several ranks
        allp = pd.DataFrame({"last_day": g["last_day"].max(), "n_inv": g["n_inv"].sum(),
                             "money": g["money"].sum()})
        rfm = R.finish_rfm(allp, ref_day)
        x = R.features(rfm)
    t2 = MPI.Wtime()

    # 3. same start on every rank, points split with Scatterv (as in Lab 2)
    c0 = K.init_plus_plus(x, a.k, a.seed) if rank == 0 else np.empty((a.k, 3))
    tc = MPI.Wtime()
    comm.Bcast(c0, root=0)
    n = comm.bcast(len(x) if rank == 0 else None, root=0)
    cnt = [n // size + (r < n % size) for r in range(size)]
    counts = [3 * m for m in cnt]
    displs = [sum(counts[:r]) for r in range(size)]
    xl = np.empty((cnt[rank], 3))
    comm.Scatterv([x, counts, displs, MPI.DOUBLE] if rank == 0 else None, xl, root=0)
    t_comm += MPI.Wtime() - tc
    cen, lab, it, tk = K.mpi_kmeans(comm, xl, c0)
    t_comm += tk
    tc = MPI.Wtime()
    labels = comm.gather(lab, root=0)
    t_comm += MPI.Wtime() - tc
    t3 = MPI.Wtime()

    times = np.array([t1 - t0, t2 - t1, t3 - t2, t_comm, t3 - t0])
    tmax = np.zeros(5) if rank == 0 else None
    comm.Reduce(times, tmax, op=MPI.MAX, root=0)       # a run is as slow as its slowest rank
    if rank == 0:
        save(rfm, np.concatenate(labels), cen, "mpi")
        log_row(dict(mode="mpi", P=size, rows=n_rows, customers=n, K=a.k, iters=it,
                     checksum=K.checksum(cen), t_read=round(tmax[0], 4), t_rfm=round(tmax[1], 4),
                     t_kmeans=round(tmax[2], 4), t_comm=round(tmax[3], 4), t_total=round(tmax[4], 4)))


for _ in range(a.repeat):
    run_serial() if a.mode == "serial" else run_mpi()

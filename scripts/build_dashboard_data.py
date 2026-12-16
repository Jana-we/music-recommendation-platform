"""Builds the small helper files the dashboard needs in data/processed/.
 - dashboard_model_results.csv : every model result printed by the notebook (sections 4, 5, 6, 8)
 - dashboard_data_quality.json : the data-quality report (notebook section 1)
 - genre_distance_hist.csv, genre_top60_matrix.csv, genre_pair_sample.csv, genre_distance_lowertri.npz : EDA / lookup data computed from the raw CSV
The notebook's own export cell (section 10) writes genre_clusters.csv, genre_recommendations.csv, dashboard_model_results.csv and dashboard_data_quality.json too;
this script only adds what the notebook does not export. Run:  python scripts/build_dashboard_data.py
"""
import json, re, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT/"data/raw/relationship_matrix_3000_genres.csv"; OUT = ROOT/"data/processed"; OUT.mkdir(parents=True, exist_ok=True)
nan = np.nan
R = []
add = lambda **k: R.append(k)
# ---- section 4: outliers / skew (validation, log1p-scale metrics) ----
for sc, m, rm, ma, r2, fs in [
 ("Before: raw target","RandomForest",1.8448,1.1062,0.0602,16.8),("Before: raw target","LinearRegression",2.4600,1.2767,-0.6710,11.2),
 ("Cap (raw, IQR)","RandomForest",1.8433,1.1040,0.0617,12.4),("Cap (raw, IQR)","LinearRegression",2.4580,1.2762,-0.6683,10.5),
 ("After: log1p target","RandomForest",1.6397,1.1552,0.2575,11.4),("After: log1p target","LinearRegression",1.7282,1.2146,0.1753,10.3),
 ("After: log1p + IQR cap","RandomForest",1.6545,1.1323,0.2441,11.2),("After: log1p + IQR cap","LinearRegression",1.7346,1.1869,0.1692,9.9)]:
    add(section="4 outliers", scenario=sc, model=m, rmse=rm, mae=ma, r2=r2, fit_seconds=fs)
# ---- section 5: missing half of the matrix (ALS) ----
for sc, n, rm, r2, rc, pr, hr in [
 ("Before: stored half only",945217,0.8221,0.8196,0.2103,0.0312,0.4634),("Naive fill: empty half = 0",1890434,2.2034,-0.2961,0.0229,0.0035,0.0655),
 ("After: empty half mirrored",1890434,0.8147,0.8228,0.2562,0.0379,0.5314),("Baseline: random",0,nan,nan,0.0073,0.0012,0.0227),
 ("Baseline: hubs (smallest average distance)",0,nan,nan,0.0104,0.0021,0.0338)]:
    add(section="5 missing values", scenario=sc, model="ALS", ratings_used=n, rmse=rm, r2=r2, **{"recall@20":rc,"precision@20":pr,"hit_rate@20":hr})
# ---- section 6: overfitting study ----
for d, tr, va, trr, var, fs in [(2,1.7973,1.7735,0.1375,0.1315,20.5),(4,1.7273,1.7052,0.2034,0.1971,20.1),(6,1.6820,1.6688,0.2447,0.2310,22.6),
                                (8,1.6334,1.6397,0.2877,0.2575,24.7),(12,1.4817,1.5970,0.4138,0.2957,38.0),(16,1.2087,1.5827,0.6099,0.3083,104.3)]:
    add(section="6 overfitting RF", scenario=f"depth {d}", model="RandomForest", train_rmse=tr, val_rmse=va, train_r2=trr, val_r2=var, fit_seconds=fs)
add(section="6 reference", scenario="Linear Regression (log1p target)", model="LinearRegression", train_r2=0.1735, val_r2=0.1753)
for rk, rg, tr, va, vr2, rc, fs in [(5,0.01,0.9886,0.9932,0.7367,0.2053,16.7),(5,0.1,1.0140,1.0157,0.7246,0.2038,13.4),(5,1.0,1.9451,1.9349,0.0006,0.0218,12.8),
                                    (30,0.01,0.4409,0.4850,0.9372,0.3964,19.3),(30,0.1,0.6996,0.7145,0.8637,0.3161,20.4),(30,1.0,1.9434,1.9332,0.0023,0.0218,19.0)]:
    add(section="6 overfitting ALS", scenario=f"rank {rk}, reg {rg}", model="ALS", rank=rk, reg=rg, train_rmse=tr, val_rmse=va, val_r2=vr2, **{"recall@20":rc}, fit_seconds=fs)
# ---- section 8: final TEST ----
add(section="8 final test", scenario="Predict the training mean", model="Predict the training mean", test_rmse=1.9418, test_r2=0.0)
add(section="8 final test", scenario="Random Forest (depth 16, name + popularity features)", model="Random Forest (depth 16, name + popularity features)", train_rmse=1.2087, val_rmse=1.5827, test_rmse=1.6117, test_r2=0.3111)
add(section="8 final test", scenario="ALS (rank 30, reg 0.01, mirrored data)", model="ALS (rank 30, reg 0.01, mirrored data)", train_rmse=0.4409, val_rmse=0.4850, test_rmse=0.4892, test_r2=0.9365)
for sc, rc, pr, hr in [("ALS (rank 30, reg 0.01)",0.3904,0.0547,0.6993),("Baseline: random",0.0098,0.0015,0.0295),("Baseline: hubs (smallest average distance)",0.0109,0.0020,0.0336)]:
    add(section="8 final test", scenario=sc, model="recommender", **{"recall@20":rc,"precision@20":pr,"hit_rate@20":hr})
pd.DataFrame(R).to_csv(OUT/"dashboard_model_results.csv", index=False)
json.dump({"filled_cells":4501500,"diagonal_cells":3000,"lower_triangle_cells":4498500,"upper_triangle_cells":0,"unparsable_cells":0,"zero_or_negative":3000,
           "nonzero_diagonal":0,"empty_cells":4498500,"pairs":4498500,"skew_raw":0.815,"skew_log1p":-2.084}, open(OUT/"dashboard_data_quality.json","w"), indent=2)

# ---- clustering summary printed by notebook section 9 (silhouette by k, PCA explained variance) ----
json.dump({"silhouette": {"3": 0.1491, "4": 0.2052, "5": 0.2096, "6": 0.2649, "7": 0.2796, "8": 0.2748}, "best_k": 7,
           "pca_explained_variance": [0.088, 0.085]}, open(OUT/"dashboard_cluster_meta.json", "w"), indent=2)

# ---- EDA data from the raw CSV ----
df = pd.read_csv(RAW, index_col=0); genres = df.columns.tolist(); N = len(genres)
A = df.to_numpy(dtype=np.float32)                       # lower triangle filled, upper triangle NaN
li = np.tril_indices(N, -1); d = A[li].astype(np.float64)
np.savez_compressed(OUT/"genre_distance_lowertri.npz", d=A[li].astype(np.float32), genres=np.array(genres))
rows = []
for scale, x in [("raw (millions)", d/1e6), ("log1p", np.log1p(d))]:
    c, e = np.histogram(x, bins=60)
    rows += [{"scale":scale,"bin_left":e[i],"bin_right":e[i+1],"count":int(c[i])} for i in range(60)]
pd.DataFrame(rows).to_csv(OUT/"genre_distance_hist.csv", index=False)
M = np.log1p(np.where(np.isnan(A), A.T, A)); M[np.arange(N), np.arange(N)] = np.nan
pd.DataFrame(M[:60,:60], index=genres[:60], columns=genres[:60]).round(3).to_csv(OUT/"genre_top60_matrix.csv")
rng = np.random.default_rng(42); pick = rng.choice(len(d), 40000, replace=False)
tok = lambda s: set(t for t in re.sub(r"[^a-z0-9]+"," ",s.lower()).split() if t)
ga = [genres[i] for i in li[1][pick]]; gb = [genres[i] for i in li[0][pick]]   # (row>col): a = column genre, b = row genre
sample = pd.DataFrame({"genre_a":ga,"genre_b":gb,"distance":d[pick],"log_dist":np.log1p(d[pick]),"shared_words":[len(tok(a)&tok(b)) for a,b in zip(ga,gb)]})
sample.to_csv(OUT/"genre_pair_sample.csv", index=False)
print("done", sample.shape, "sample corr(shared words, log_dist) =", round(sample.shared_words.corr(sample.log_dist),3))

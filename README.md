# Music Recommendation Platform: genre relationships with Apache Spark

Big Data Analytics course project. We analyse a 3,000 x 3,000 matrix of distances between Spotify music genres (4,498,500 genre pairs) with **PySpark**, build an **ALS** genre-to-genre recommender, cluster the genres, and present everything in an interactive **Streamlit** dashboard.

**Headline results (held-out test pairs):** ALS RMSE 0.489 and R2 0.9365 (log1p scale); recall@20 of closely related genres 0.390, about 40x a random recommender.

## What is in this folder

| Path | What it is | Requirement |
|---|---|---|
| `01_Phase1_Proposal_Sheet.docx` | Proposal sheet: dataset link, source attribution, description | Phase 1 |
| `notebooks/02_03_genre_relationship_pyspark_eda_ml.ipynb` | PySpark notebook: cleaning, transformations, EDA, ML (your existing notebook, unchanged) | Phases 2-3, source code |
| `dashboard/` | Streamlit dashboard (`app.py`, `requirements.txt`, theme) | Phase 4, working dashboard |
| `02_Final_Report.docx` | Concise report: problem, dataset, method, Spark usage, results, dashboard, conclusion | Phase 5 |
| `03_Presentation.pptx` | 12-slide presentation with speaker notes | Phase 5 |
| `README.md` | This file: setup and running instructions | Phase 5 |
| `data/DATA_SOURCE.md` | Dataset source and attribution | Dataset attribution |
| `data/raw/` | The original CSV (unmodified copy) | Dataset |
| `data/processed/` | Files the dashboard reads (see below) | |
| `scripts/` | `build_dashboard_data.py` (helper data), `make_figures.py` (report figures) | |
| `report/figures/` | Charts used in the report | |

## Before you submit

* Fill in the highlighted team name, member names, course and instructor in the proposal sheet and report, and the bracketed fields on slide 1 of the presentation.
* Open the Kaggle link in `data/DATA_SOURCE.md` once to confirm it and copy the licence.

## Requirements

* **Python 3.9+**
* **Java 17 or newer** (Spark needs it; check with `java -version`)
* For the notebook: `pyspark==3.5.3 pandas numpy matplotlib seaborn jupyter`
* For the dashboard: `streamlit plotly pandas numpy` (see `dashboard/requirements.txt`)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install pyspark==3.5.3 pandas numpy matplotlib seaborn jupyter
pip install -r dashboard/requirements.txt
```

## Run the dashboard

```bash
cd dashboard
streamlit run app.py
```

Open http://localhost:8501. The dashboard reads the files in `data/processed/`, so it works straight away and does not need Spark running. The first load takes a few seconds while it reads the 4.5 M pair distances.

Use the **sidebar** to filter clusters and popularity rank, choose a **seed genre** and the number of recommendations. The five tabs are: Overview & data quality, EDA, Genre map & clusters, Recommender, Model results.

## Run the notebook (PySpark)

The notebook expects to be run from the `notebooks/` folder with the CSV in `data/raw/` (already the case here):

```bash
cd notebooks
jupyter notebook 02_03_genre_relationship_pyspark_eda_ml.ipynb
```

Run all cells top to bottom. Sizes (sample sizes, trees, ALS settings) are in the configuration cell near the top. It uses `local[*]` mode with a 2 GB driver; the default `ALS_PCT = 30` runs on a laptop, set it to 100 to use every pair if you have more RAM. Section 10 exports `genre_clusters.csv`, `genre_recommendations.csv`, `genre_model_results.csv` and `genre_data_quality.json` to `data/processed/`.

## Files the dashboard reads (`data/processed/`)

| File | Comes from |
|---|---|
| `genre_clusters.csv`, `genre_recommendations.csv` | Notebook section 10 (re-running the notebook overwrites them; the dashboard accepts the notebook's layout) |
| `dashboard_model_results.csv`, `dashboard_data_quality.json`, `dashboard_cluster_meta.json` | `scripts/build_dashboard_data.py` (the numbers printed by the notebook) |
| `genre_distance_hist.csv`, `genre_top60_matrix.csv`, `genre_pair_sample.csv`, `genre_distance_lowertri.npz` | `scripts/build_dashboard_data.py`, computed from the raw CSV (EDA charts and the pair lookup) |

To rebuild the helper files from the project root: `python scripts/build_dashboard_data.py`. To redraw the report figures: `python scripts/make_figures.py`.

## Dataset

Spotify's Top 3000 Music Genres - Network, by georgeggcoco on Kaggle, based on Glenn McDonald's *Every Noise at Once*. Full attribution in `data/DATA_SOURCE.md`.

## Troubleshooting

* **`JAVA_HOME` / "Java gateway process exited"**: install Java 17+ and make sure `java -version` works in the same terminal.
* **Out of memory in the notebook**: lower `ALS_PCT` or `RF_PER_MILLE` in the configuration cell.
* **`streamlit: command not found`**: activate the virtual environment, or run `python -m streamlit run app.py`.
* **Port already in use**: `streamlit run app.py --server.port 8502`.

# Wholesale Dealer Segments by Annual Spend

**Module VII – Unsupervised Learning | CO4**

A food distributor groups its wholesale dealers into spending segments using **K-Means clustering**
and deploys a **Streamlit** app that assigns any new dealer to a segment and suggests an offer.

## Project files

| File | Purpose |
|---|---|
| `dealer_segmentation.ipynb` | Jupyter notebook: dataset creation, scaling, K-Means, profiling, saving model |
| `dealers.csv` | Synthetic dataset — 440 dealers, 5 spend features + cluster & segment labels |
| `profile.csv` | Average spend per segment + dealer counts |
| `offers.csv` | One suggested offer per segment |
| `scaler.pkl` | Saved `StandardScaler` (must be used before prediction) |
| `kmeans_model.pkl` | Saved trained `KMeans` model (k = 4) |
| `cluster_names.pkl` | Mapping of cluster id → segment name |
| `app.py` | Streamlit **Segment Finder** app |
| `.streamlit/config.toml` | Forces the light theme + project colour palette so all text stays readable |
| `report.md` | Half-page project report |
| `PROJECT_DOCUMENTATION.md` / `.pdf` | Complete project documentation |
| `PRESENTATION_SCRIPT.txt`, `ML_CONCEPTS_AND_VIVA.txt`, `PROJECT_WORKFLOW.txt`, `QUICK_REVISION.txt` | Exam preparation material |
| `requirements.txt` | Python dependencies |

## Setup

Use the project virtual environment (Python with scikit-learn 1.9.x):

```bash
cd "ML Major Project"
source .venv/bin/activate        # or use your 'ml-college' Jupyter kernel environment
pip install -r requirements.txt
```

## Run the notebook

Open `dealer_segmentation.ipynb` in Jupyter and run all cells
(kernel: **ml-college** or the project `.venv`). It regenerates
`dealers.csv`, `profile.csv`, `offers.csv`, `scaler.pkl`,
`kmeans_model.pkl` and `cluster_names.pkl`.

## Run the Streamlit app

From the project folder (the app loads files using relative paths):

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

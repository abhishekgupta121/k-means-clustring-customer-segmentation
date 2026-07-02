# 🧩 Segmentation Studio — KMeans Clustering Dashboard

An interactive Streamlit dashboard built around a trained **KMeans** clustering model — 3 clusters, 9 input features. Made for exploring, predicting, and explaining customer/data segments without writing a single line of extra code.

---

## 📁 What's in this project

```
segmentation-studio/
├── app.py               # Streamlit app — 5 pages
├── kmeans_model.pkl     # Trained KMeans model (k=3, 9 features)
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── README.html          # Interactive version of this readme (open in browser)
```

---

## ⚙️ Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.
Keep `kmeans_model.pkl` in the same folder as `app.py` — the app loads it directly.

---

## 🖥️ Pages / Features

### 1. 📊 Overview
- KPI cards: number of clusters, features used, inertia (WCSS), iterations to converge
- Cluster size distribution (pie chart)
- PCA scatter plot — projects the 9D data into 2D so clusters are visually separable, centroids marked
- Feature-average heatmap across clusters

### 2. 🔮 Predict a Record
- Sliders for all 9 input features
- Live cluster prediction on submit
- Bar chart: distance from your input to every cluster centroid
- Radar chart: your input vs. the predicted cluster's centroid, feature by feature

### 3. 📁 Batch Prediction
- Upload a CSV with 9 numeric columns
- Predicts a cluster for every row
- Shows resulting cluster distribution
- Download the labeled results as CSV
- Downloadable CSV template included

### 4. 🧬 Cluster Explorer
- Select any subset of clusters to compare
- Radar chart overlay of centroids
- Grouped bar chart, feature by feature

### 5. ⚙️ Model Info
- All model hyperparameters (init, n_init, max_iter, tol, algorithm, random_state)
- Fit diagnostics (inertia, iterations to converge)
- Raw centroid table

---

## 🛠️ Built With

| Tool | Purpose |
|---|---|
| Streamlit | Dashboard framework |
| scikit-learn | KMeans model |
| Plotly | Interactive charts |
| pandas / NumPy | Data handling |
| PCA | 2D projection for visualization |

---

## 📝 Notes

- The model expects **9 standardized (scaled) numeric features** in the same order used during training.
- Original training data isn't bundled with the model, so the Overview page's demo scatter/pie charts use points simulated around the real centroids (clearly labeled) — swap in real data via `pd.read_csv()` inside `app.py` for a fully live view.
- All predictions, centroids, and hyperparameters shown elsewhere in the app come directly from the actual trained model — nothing else is simulated.

---

## 📌 Model Summary

- **Algorithm:** KMeans (scikit-learn)
- **Clusters (k):** 3
- **Features:** 9
- **Inertia:** ~831.5
- **Converged in:** 4 iterations
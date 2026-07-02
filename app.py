"""
Customer Segmentation Dashboard — KMeans Clustering
Author: (your name here)

Run locally:
    pip install streamlit plotly pandas numpy scikit-learn
    streamlit run app.py
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "kmeans_model.pkl"

# ------------------------------------------------------------------
# CUSTOM STYLING
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
    }
    .metric-card h2 { margin: 0; font-size: 28px; color: #60a5fa; }
    .metric-card p { margin: 4px 0 0 0; color: #9ca3af; font-size: 13px; }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; }
    .cluster-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CLUSTER_COLORS = ["#60a5fa", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#f87171"]


# ------------------------------------------------------------------
# CACHED LOADERS
# ------------------------------------------------------------------
@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def get_feature_names(n_features: int):
    # No feature names were stored with the model, so generic labels are
    # used. Rename this list to match your real dataset's columns.
    return [f"Feature_{i+1}" for i in range(n_features)]


@st.cache_data
def simulate_reference_population(_centers: np.ndarray, n_per_cluster: int = 150, seed: int = 42):
    """Generate illustrative points around each centroid so the dashboard
    has something to plot. Replace this with your real training data
    (e.g. pd.read_csv) for production use."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i, center in enumerate(_centers):
        pts = rng.normal(loc=center, scale=0.6, size=(n_per_cluster, len(center)))
        rows.append(pts)
        labels.extend([i] * n_per_cluster)
    data = np.vstack(rows)
    return data, np.array(labels)


model = load_model(MODEL_PATH)
n_features = model.n_features_in_
n_clusters = model.n_clusters
feature_names = get_feature_names(n_features)
demo_X, demo_labels = simulate_reference_population(model.cluster_centers_)

# ------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------------
st.sidebar.title("🧩 Segmentation Studio")
st.sidebar.caption("KMeans clustering dashboard")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Overview", "🔮 Predict a Record", "📁 Batch Prediction", "🧬 Cluster Explorer", "⚙️ Model Info"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Model:** KMeans  \n**Clusters:** {n_clusters}  \n**Features:** {n_features}"
)
st.sidebar.info("💡 Demo data on the Overview / Explorer pages is simulated around the model's real centroids so the dashboard is fully functional without the original training set.")

# ------------------------------------------------------------------
# PAGE: OVERVIEW
# ------------------------------------------------------------------
if page == "📊 Overview":
    st.title("Customer Segmentation Dashboard")
    st.caption("An interactive view into a trained KMeans clustering model")

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in zip(
        [c1, c2, c3, c4],
        ["Clusters", "Features Used", "Inertia (WCSS)", "Iterations to Converge"],
        [n_clusters, n_features, f"{model.inertia_:.1f}", model.n_iter_],
    ):
        col.markdown(
            f"""<div class="metric-card"><h2>{value}</h2><p>{label}</p></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("### Cluster Distribution (simulated reference population)")
    dist_df = pd.DataFrame({"Cluster": [f"Cluster {i}" for i in demo_labels]})
    counts = dist_df["Cluster"].value_counts().reset_index()
    counts.columns = ["Cluster", "Count"]

    col_a, col_b = st.columns([1, 1.4])
    with col_a:
        fig_pie = px.pie(
            counts, names="Cluster", values="Count", hole=0.55,
            color_discrete_sequence=CLUSTER_COLORS,
        )
        fig_pie.update_layout(template="plotly_dark", margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        pca = PCA(n_components=2)
        proj = pca.fit_transform(demo_X)
        centers_proj = pca.transform(model.cluster_centers_)
        plot_df = pd.DataFrame(proj, columns=["PC1", "PC2"])
        plot_df["Cluster"] = [f"Cluster {c}" for c in demo_labels]

        fig_scatter = px.scatter(
            plot_df, x="PC1", y="PC2", color="Cluster",
            color_discrete_sequence=CLUSTER_COLORS, opacity=0.6,
        )
        fig_scatter.add_trace(
            go.Scatter(
                x=centers_proj[:, 0], y=centers_proj[:, 1],
                mode="markers", marker=dict(symbol="x", size=16, color="white"),
                name="Centroids",
            )
        )
        fig_scatter.update_layout(
            template="plotly_dark", title="PCA Projection of Clusters",
            margin=dict(t=40, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("### Feature Averages by Cluster")
    centers_df = pd.DataFrame(model.cluster_centers_, columns=feature_names)
    centers_df.index = [f"Cluster {i}" for i in range(n_clusters)]
    fig_heat = px.imshow(
        centers_df, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
    )
    fig_heat.update_layout(template="plotly_dark", margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig_heat, use_container_width=True)


# ------------------------------------------------------------------
# PAGE: PREDICT A SINGLE RECORD
# ------------------------------------------------------------------
elif page == "🔮 Predict a Record":
    st.title("🔮 Predict Cluster for a Record")
    st.caption("Enter feature values (standardized scale, same as training data) to see which segment it belongs to.")

    with st.form("predict_form"):
        cols = st.columns(3)
        values = []
        for i, feat in enumerate(feature_names):
            with cols[i % 3]:
                v = st.slider(feat, -3.0, 3.0, 0.0, 0.05)
                values.append(v)
        submitted = st.form_submit_button("Predict Cluster", use_container_width=True)

    if submitted:
        X = np.array(values).reshape(1, -1)
        pred = int(model.predict(X)[0])
        dists = model.transform(X)[0]

        color = CLUSTER_COLORS[pred % len(CLUSTER_COLORS)]
        st.markdown(
            f"""<h3>Predicted Segment:
            <span class="cluster-badge" style="background:{color};">Cluster {pred}</span></h3>""",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([1, 1.3])
        with col1:
            st.markdown("#### Distance to Each Centroid")
            dist_df = pd.DataFrame(
                {"Cluster": [f"Cluster {i}" for i in range(n_clusters)], "Distance": dists}
            )
            fig = px.bar(
                dist_df, x="Cluster", y="Distance", color="Cluster",
                color_discrete_sequence=CLUSTER_COLORS,
            )
            fig.update_layout(template="plotly_dark", showlegend=False, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Your Input vs. Cluster Centroid")
            radar_df = pd.DataFrame(
                {"Feature": feature_names, "Your Input": values, "Cluster Centroid": model.cluster_centers_[pred]}
            )
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(r=radar_df["Your Input"], theta=radar_df["Feature"], fill="toself", name="Your Input"))
            fig_radar.add_trace(go.Scatterpolar(r=radar_df["Cluster Centroid"], theta=radar_df["Feature"], fill="toself", name="Centroid"))
            fig_radar.update_layout(template="plotly_dark", polar=dict(radialaxis=dict(visible=True)), margin=dict(t=10))
            st.plotly_chart(fig_radar, use_container_width=True)


# ------------------------------------------------------------------
# PAGE: BATCH PREDICTION
# ------------------------------------------------------------------
elif page == "📁 Batch Prediction":
    st.title("📁 Batch Prediction")
    st.caption(f"Upload a CSV with {n_features} numeric columns (same scale/order as training data) to cluster many records at once.")

    st.download_button(
        "⬇️ Download sample template",
        pd.DataFrame(columns=feature_names).to_csv(index=False),
        file_name="template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Preview:", df.head())

        if df.shape[1] < n_features:
            st.error(f"Expected at least {n_features} numeric columns, found {df.shape[1]}.")
        else:
            X = df.iloc[:, :n_features].values
            preds = model.predict(X)
            df["Predicted_Cluster"] = preds

            st.success(f"Predicted clusters for {len(df)} records.")
            c1, c2 = st.columns([1, 1.3])
            with c1:
                vc = df["Predicted_Cluster"].value_counts().sort_index()
                fig = px.bar(
                    x=[f"Cluster {i}" for i in vc.index], y=vc.values,
                    color=[f"Cluster {i}" for i in vc.index],
                    color_discrete_sequence=CLUSTER_COLORS, labels={"x": "Cluster", "y": "Count"},
                )
                fig.update_layout(template="plotly_dark", showlegend=False, margin=dict(t=10))
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.dataframe(df, use_container_width=True, height=350)

            st.download_button(
                "⬇️ Download results as CSV",
                df.to_csv(index=False),
                file_name="clustered_results.csv",
                mime="text/csv",
            )


# ------------------------------------------------------------------
# PAGE: CLUSTER EXPLORER
# ------------------------------------------------------------------
elif page == "🧬 Cluster Explorer":
    st.title("🧬 Cluster Explorer")
    st.caption("Compare clusters feature-by-feature.")

    selected = st.multiselect(
        "Select clusters to compare",
        [f"Cluster {i}" for i in range(n_clusters)],
        default=[f"Cluster {i}" for i in range(n_clusters)],
    )
    sel_idx = [int(s.split()[-1]) for s in selected]

    if sel_idx:
        fig = go.Figure()
        for i in sel_idx:
            fig.add_trace(
                go.Scatterpolar(
                    r=model.cluster_centers_[i], theta=feature_names, fill="toself",
                    name=f"Cluster {i}", line=dict(color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)]),
                )
            )
        fig.update_layout(template="plotly_dark", polar=dict(radialaxis=dict(visible=True)), title="Centroid Comparison")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Feature-wise Bar Comparison")
        comp_df = pd.DataFrame(model.cluster_centers_[sel_idx], columns=feature_names, index=[f"Cluster {i}" for i in sel_idx]).T
        fig_bar = px.bar(comp_df, barmode="group", color_discrete_sequence=CLUSTER_COLORS)
        fig_bar.update_layout(template="plotly_dark", margin=dict(t=10))
        st.plotly_chart(fig_bar, use_container_width=True)


# ------------------------------------------------------------------
# PAGE: MODEL INFO
# ------------------------------------------------------------------
elif page == "⚙️ Model Info":
    st.title("⚙️ Model Information")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Hyperparameters")
        st.json(
            {
                "n_clusters": model.n_clusters,
                "init": model.init,
                "n_init": model.n_init,
                "max_iter": model.max_iter,
                "tol": model.tol,
                "algorithm": model.algorithm,
                "random_state": model.random_state,
            }
        )
    with col2:
        st.markdown("#### Fit Diagnostics")
        st.json(
            {
                "inertia_": float(model.inertia_),
                "n_iter_": int(model.n_iter_),
                "n_features_in_": int(model.n_features_in_),
            }
        )

    st.markdown("#### Raw Cluster Centroids")
    st.dataframe(
        pd.DataFrame(model.cluster_centers_, columns=feature_names, index=[f"Cluster {i}" for i in range(n_clusters)]),
        use_container_width=True,
    )

    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn KMeans · Plotly")
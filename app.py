import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from scipy.cluster.hierarchy import dendrogram

from src.preprocessing import load_data
from src.preprocessing import clean_data
from src.preprocessing import scale_features

from src.clustering import (
    find_wcss,
    apply_kmeans,
    calculate_silhouette,
    apply_hierarchical,
    create_dendrogram_data
)

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

# Consistent, compact chart styling used across the whole app
plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})

# TITLE
st.title("Customer Segmentation Dashboard")

# LOAD DATA
df = load_data("store_customers.csv")

# DATASET OVERVIEW
st.header("Dataset Overview")



col1, col2, col3 = st.columns(3)

col1.metric("Customers", len(df))
col2.metric("Avg Age", round(df["Age"].mean(), 1))
col3.metric(
    "Avg Income",
    f"${round(df['Annual Income (k$)'].mean(),1)}k"
)

st.dataframe(df.head())  

# CLEAN DATA
clean_df = clean_data(df)

st.header("Data Cleaning Summary")
st.write("Missing Values")
st.dataframe(clean_df.isnull().sum(), use_container_width=True, height=180)

# FEATURE SELECTION
features = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

scaled_data = scale_features(clean_df, features)

# SIDEBAR
st.sidebar.header("Settings")

num_clusters = st.sidebar.slider(
    "Select Number of Clusters",
    2,
    10,
    5
)

# ELBOW METHOD + KMEANS CLUSTER VIZ (side by side)
st.header("Elbow Method & Cluster Visualization")

wcss = find_wcss(scaled_data)
labels, model = apply_kmeans(scaled_data, num_clusters)
clean_df["Cluster"] = labels

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.plot(range(1, 11), wcss, marker="o", markersize=4, linewidth=1.5)
    ax.set_title("Elbow Method")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

with col2:
    fig2, ax2 = plt.subplots(figsize=(4.5, 3))
    sns.scatterplot(
        data=clean_df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set2",
        s=60,
        ax=ax2
    )
    ax2.set_title("K-Means Clusters")
    ax2.legend(fontsize=7, title_fontsize=8)
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

# SILHOUETTE SCORE
score = calculate_silhouette(scaled_data, labels)

st.header("Clustering Performance")
st.metric("Silhouette Score", round(score, 3))

# CLUSTER FILTER
st.header("Interactive Cluster Filter")

selected_cluster = st.selectbox(
    "Select Cluster",
    sorted(clean_df["Cluster"].unique())
)

filtered_df = clean_df[clean_df["Cluster"] == selected_cluster]
st.dataframe(filtered_df, use_container_width=True, height=250)

# INSIGHTS
st.header("Customer Insights")

cluster_summary = clean_df.groupby("Cluster")[features].mean()
st.dataframe(cluster_summary, use_container_width=True)

# HEATMAP + HIERARCHICAL CLUSTERING (side by side)
st.header("Correlation & Hierarchical Clustering")

hc_labels = apply_hierarchical(scaled_data, num_clusters)
clean_df["HC_Cluster"] = hc_labels

col1, col2 = st.columns(2)

with col1:
    heatmap_df = clean_df[features].copy()
    heatmap_df.columns = ["Age", "Annual Income", "Spending Score"]
    corr = heatmap_df.corr()

    fig3, ax3 = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="GnBu",
        linewidths=0.5,
        square=True,
        cbar=True,
        annot_kws={"size": 10},
        ax=ax3
    )
    ax3.set_title("Correlation Heatmap", fontsize=11, pad=8)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    fig3.tight_layout()
    st.pyplot(fig3, use_container_width=True)

with col2:
    fig4, ax4 = plt.subplots(figsize=(4.5, 3.8))
    sns.scatterplot(
        data=clean_df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="HC_Cluster",
        palette="Set1",
        s=60,
        ax=ax4
    )
    ax4.set_title("Hierarchical Clustering Segments")
    ax4.legend(fontsize=7, title_fontsize=8)
    fig4.tight_layout()
    st.pyplot(fig4, use_container_width=True)

# DENDROGRAM
st.header("Dendrogram")

linked = create_dendrogram_data(scaled_data)

fig5, ax5 = plt.subplots(figsize=(9, 3.5))
dendrogram(linked, ax=ax5)
ax5.set_title("Hierarchical Clustering Dendrogram")
ax5.set_xlabel("Customers")
ax5.set_ylabel("Distance")
fig5.tight_layout()
st.pyplot(fig5, use_container_width=True)

# 3D VISUALIZATION
st.header("3D Cluster Visualization")

fig_3d = px.scatter_3d(
    clean_df,
    x="Age",
    y="Annual Income (k$)",
    z="Spending Score (1-100)",
    color=clean_df["Cluster"].astype(str),
    title="3D Customer Segmentation"
)
fig_3d.update_layout(
    height=500,
    margin=dict(l=0, r=0, t=40, b=0)
)
st.plotly_chart(fig_3d, use_container_width=True)

# BUSINESS RECOMMENDATIONS
st.header("Business Recommendations")

col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    **High Income + High Spending**
    - Offer premium memberships
    - Introduce loyalty rewards

    **Low Income + High Spending**
    - Offer discount bundles
    - Introduce referral programs
    """)
with col2:
    st.markdown("""
    **High Income + Low Spending**
    - Provide personalized promotions
    - Improve engagement campaigns

    **Low Income + Low Spending**
    - Focus on awareness campaigns
    - Promote entry-level products
    """)

# DOWNLOAD DATA
st.header("Download Clustered Dataset")

csv = clean_df.to_csv(index=False)

st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name="clustered_customers.csv",
    mime="text/csv"
)
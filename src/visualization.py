import matplotlib.pyplot as plt
import seaborn as sns

def elbow_plot(wcss):

    fig, ax = plt.subplots(figsize=(7,4))

    ax.plot(range(1,11), wcss, marker='o')
    ax.set_title("Elbow Method")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")

    return fig

def cluster_plot(df):

    fig, ax = plt.subplots(figsize=(7,4))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set2",
        ax=ax
    )

    return fig
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage


def find_wcss(data):
    """
    Calculate WCSS values for the Elbow Method.
    """

    wcss = []

    for i in range(1, 11):

        model = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        model.fit(data)

        wcss.append(model.inertia_)

    return wcss


def apply_kmeans(data, clusters=5):
    """
    Apply K-Means clustering.
    """

    model = KMeans(
        n_clusters=clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(data)

    return labels, model


def calculate_silhouette(data, labels):
    """
    Calculate Silhouette Score.
    """

    score = silhouette_score(data, labels)

    return round(score, 3)


def apply_hierarchical(data, clusters=5):
    """
    Apply Hierarchical Clustering.
    """

    model = AgglomerativeClustering(
        n_clusters=clusters
    )

    labels = model.fit_predict(data)

    return labels


def create_dendrogram_data(data):
    """
    Generate linkage matrix for dendrogram.
    """

    linked = linkage(
        data,
        method="ward"
    )

    return linked

import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score


def test_kmeans_clustering():
    X = np.array([
        [1, 2], [1, 3], [2, 2],
        [8, 8], [8, 9], [9, 8]
    ])

    model = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    assert len(labels) == len(X)
    assert len(set(labels)) == 2


def test_dbscan_clustering():
    X = np.array([
        [1, 2], [1, 3], [2, 2],
        [8, 8], [8, 9], [9, 8]
    ])

    model = DBSCAN(eps=2, min_samples=2)
    labels = model.fit_predict(X)

    assert len(labels) == len(X)
    assert len(set(labels) - {-1}) >= 1


def test_hierarchical_clustering():
    X = np.array([
        [1, 2], [1, 3], [2, 2],
        [8, 8], [8, 9], [9, 8]
    ])

    model = AgglomerativeClustering(n_clusters=2)
    labels = model.fit_predict(X)

    assert len(labels) == len(X)
    assert len(set(labels)) == 2


def test_silhouette_score():
    X = np.array([
        [1, 2], [1, 3], [2, 2],
        [8, 8], [8, 9], [9, 8]
    ])

    labels = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    ).fit_predict(X)

    score = silhouette_score(X, labels)

    assert -1 <= score <= 1

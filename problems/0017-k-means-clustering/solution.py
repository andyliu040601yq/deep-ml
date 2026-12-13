import numpy as np

def k_means_clustering(
    points: list[tuple[float, ...]],
    k: int,
    initial_centroids: list[tuple[float, ...]],
    max_iterations: int,
) -> list[tuple[float, ...]]:
    centroids = list(initial_centroids)

    for _ in range(max_iterations):
        clusters = [[] for _ in range(k)]

        for point in points:
            distances = [
                sum((p - c) ** 2 for p, c in zip(point, centroid))
                for centroid in centroids
            ]
            closest = distances.index(min(distances))
            clusters[closest].append(point)

        for i, cluster in enumerate(clusters):
            if cluster:
                centroids[i] = tuple(np.mean(cluster, axis=0))

    return [tuple(round(float(c), 4) for c in centroid) for centroid in centroids]
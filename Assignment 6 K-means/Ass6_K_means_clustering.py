import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def main():
    # Load dataset
    data = pd.read_csv('Ass6_dataset.csv')

    # Check for missing values and drop if any
    if data.isnull().values.any():
        data = data.dropna()

    # Assuming all columns are features for clustering
    X = data.values

    # Define number of clusters (k)
    k = 3  # This can be adjusted or parameterized

    # Initialize and fit KMeans
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)

    # Get cluster centers and labels
    centers = kmeans.cluster_centers_
    labels = kmeans.labels_

    print("Cluster Centers:")
    print(centers)
    print("\nCluster Labels:")
    print(labels)

    # Visualize clusters if data is 2D
    if X.shape[1] == 2:
        plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
        plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x')
        plt.title('K-means Clustering (2D)')
        plt.show()

if __name__ == "__main__":
    main()

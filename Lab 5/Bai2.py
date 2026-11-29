# Bài 2: Gom cụm với K-Means
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Tạo dữ liệu giả lập gồm 3 cụm
X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)

# Áp dụng K-Means với 3 cụm
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_

print("Tọa độ các tâm cụm (centroids):")
for i, c in enumerate(centroids):
    print(f"  Cụm {i}: ({c[0]:.3f}, {c[1]:.3f}) - {(labels == i).sum()} điểm")
print(f"Inertia (tổng bình phương khoảng cách tới tâm cụm): {kmeans.inertia_:.2f}")

# Trực quan hóa kết quả gom cụm và các tâm cụm
plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30, alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=250,
            edgecolors="black", label="Centroids")
plt.title("Kết quả gom cụm K-Means (k = 3)")
plt.xlabel("Đặc trưng 1")
plt.ylabel("Đặc trưng 2")
plt.legend()
plt.tight_layout()
plt.savefig("Bai2_kmeans.png")
print("\nĐã lưu hình vào Bai2_kmeans.png")
plt.show()

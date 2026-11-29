# Bài 1: Phân loại với K-Nearest Neighbors (KNN)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Tải dữ liệu iris: 150 mẫu, 4 đặc trưng, 3 lớp
iris = load_iris()
X, y = iris.data, iris.target

# Chia dữ liệu theo tỉ lệ 7:3 (stratify để giữ tỉ lệ các lớp)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")

# Huấn luyện KNN với k = 5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Dự đoán và đánh giá
y_pred = knn.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Độ chính xác (accuracy) của KNN (k=5): {acc:.4f}")

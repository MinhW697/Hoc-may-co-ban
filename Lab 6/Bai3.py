# Bài 3: Tinh chỉnh siêu tham số (Tuning) với Grid Search
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

# Tải dữ liệu breast_cancer: 569 mẫu, 30 đặc trưng, 2 lớp
data = load_breast_cancer()
X, y = data.data, data.target

# Mô hình KNN
knn = KNeighborsClassifier()

# Lưới tham số cần tinh chỉnh
param_grid = {
    "n_neighbors": list(range(1, 21)),
    "weights": ["uniform", "distance"],
}

# GridSearchCV với 5-fold
grid = GridSearchCV(knn, param_grid, cv=5, scoring="accuracy")
grid.fit(X, y)

print("Bộ tham số tốt nhất (best_params_):", grid.best_params_)
print(f"Độ chính xác cao nhất (best_score_): {grid.best_score_:.4f}")

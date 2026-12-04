# Bài 4: Chương trình hoàn chỉnh - Xây dựng và Tối ưu mô hình
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# 1. Tải dữ liệu wine: 178 mẫu, 13 đặc trưng, 3 lớp
wine = load_wine()
X, y = wine.data, wine.target

# 2. Chia Train/Test (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")

# 3 + 4. Chuẩn hóa bằng StandardScaler + mô hình SVC
# Đặt trong Pipeline để scaler chỉ fit trên phần train của mỗi fold (tránh rò rỉ dữ liệu)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC()),
])

# 5. GridSearchCV trên tập Train
param_grid = {
    "svc__C": [0.01, 0.1, 1, 10, 100],
    "svc__kernel": ["linear", "rbf", "poly"],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy")

# 6. GridSearchCV tự động huấn luyện lại mô hình tốt nhất trên toàn bộ tập Train (refit=True)
grid.fit(X_train, y_train)
print("Tham số tốt nhất:", grid.best_params_)
print(f"Accuracy CV tốt nhất trên Train: {grid.best_score_:.4f}")

# 7. Dự đoán trên tập Test và in classification_report
y_pred = grid.predict(X_test)
print(f"\nAccuracy trên tập Test: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=wine.target_names))

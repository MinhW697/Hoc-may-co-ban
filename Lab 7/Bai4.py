# Bài 4: Chương trình Demo Pipeline kết hợp GridSearchCV
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Tải dữ liệu breast_cancer: 569 mẫu, 30 đặc trưng, 2 lớp
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Chia Train/Test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")

# 3. Pipeline: make_pipeline tự đặt tên bước theo tên lớp viết thường
#    -> "standardscaler", "randomforestclassifier"
pipe = make_pipeline(StandardScaler(), RandomForestClassifier(random_state=42))

# 4. Tinh chỉnh siêu tham số của Random Forest bên trong Pipeline
param_grid = {
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [None, 10, 20],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy")
grid.fit(X_train, y_train)

# 5. Kết quả
print("\nAccuracy CV trung bình của từng bộ tham số:")
for params, score in zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"]):
    print(f"  n_estimators={params['randomforestclassifier__n_estimators']:<3} "
          f"max_depth={str(params['randomforestclassifier__max_depth']):<4} -> {score:.4f}")

print("\nTham số tốt nhất:", grid.best_params_)
print(f"Accuracy CV tốt nhất: {grid.best_score_:.4f}")
print(f"Accuracy trên tập Test: {accuracy_score(y_test, grid.predict(X_test)):.4f}")

# Bài 3: Tối ưu và Đánh giá nâng cao
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay)

# Dữ liệu giống Bài 1
X, y = make_classification(n_samples=1000, n_features=8, n_informative=5,
                           n_redundant=2, weights=[0.7, 0.3], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Đổi mô hình trong Pipeline thành Random Forest
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42)),
])

# Lưới siêu tham số (tên = <tên bước>__<tham số>)
param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [None, 5, 10, 20],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

print("Tham số tốt nhất:", grid.best_params_)
print(f"Accuracy CV tốt nhất: {grid.best_score_:.4f}")

# Dự đoán tập Test bằng mô hình tối ưu
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
print(f"Accuracy trên tập Test: {accuracy_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Ở lại", "Rời bỏ"]))

# Vẽ Confusion Matrix
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Ở lại", "Rời bỏ"], cmap="Blues"
)
disp.ax_.set_title("Confusion Matrix - Random Forest tối ưu")
plt.tight_layout()
plt.savefig("Bai3_confusion_matrix.png", dpi=120)
plt.show()

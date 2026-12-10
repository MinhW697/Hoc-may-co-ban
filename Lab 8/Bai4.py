# Bài 4: Chương trình hoàn chỉnh & Xuất mô hình
# Quy trình End-to-End: Dữ liệu -> Tiền xử lý -> Baseline -> Tối ưu -> Đánh giá -> Lưu/Nạp mô hình
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay)

FEATURES = ["tenure", "monthly_charges", "total_charges", "num_products",
            "support_calls", "contract_length", "late_payments", "usage_hours"]
LABELS = ["Ở lại", "Rời bỏ"]
MODEL_FILE = "churn_model.pkl"

# ===================== BƯỚC 1: DỮ LIỆU & TIỀN XỬ LÝ =====================
# Tạo dữ liệu giả lập bài toán Churn: 1000 mẫu, 8 đặc trưng, 2 lớp (70% - 30%)
X, y = make_classification(n_samples=1000, n_features=8, n_informative=5,
                           n_redundant=2, weights=[0.7, 0.3], random_state=42)
df = pd.DataFrame(X, columns=FEATURES)
df["churn"] = y
print("Kích thước dữ liệu:", df.shape)
print("Phân bố nhãn:", df["churn"].value_counts().to_dict())

# Tách đặc trưng (X) và nhãn (y)
X = df[FEATURES]
y = df["churn"]

# Chia Train/Test 75% - 25%, giữ nguyên tỉ lệ nhãn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} mẫu | Test: {len(X_test)} mẫu")

# ===================== BƯỚC 2: BASELINE MODEL =====================
# Pipeline: chuẩn hóa -> Logistic Regression làm mốc so sánh
baseline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
baseline.fit(X_train, y_train)
acc_base = accuracy_score(y_test, baseline.predict(X_test))
print(f"\n[Baseline] Logistic Regression - Accuracy Test: {acc_base:.4f}")

# ===================== BƯỚC 3: TỐI ƯU & ĐÁNH GIÁ =====================
# Thay mô hình bằng Random Forest và dò siêu tham số bằng GridSearchCV (5-fold)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42)),
])
param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [None, 5, 10, 20],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)
best_model = grid.best_estimator_   # Pipeline đã huấn luyện với tham số tốt nhất

y_pred = best_model.predict(X_test)
acc_best = accuracy_score(y_test, y_pred)
print(f"\n[Tối ưu] Tham số tốt nhất: {grid.best_params_}")
print(f"[Tối ưu] Accuracy CV: {grid.best_score_:.4f} | Accuracy Test: {acc_best:.4f}")
print(f"Cải thiện so với Baseline: {(acc_best - acc_base) * 100:+.2f} điểm %")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=LABELS))

# Confusion Matrix
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
                                               display_labels=LABELS, cmap="Blues")
disp.ax_.set_title("Confusion Matrix - Random Forest tối ưu")
plt.tight_layout()
plt.savefig("Bai4_confusion_matrix.png", dpi=120)
plt.close()

# ===================== BƯỚC 4: LƯU & NẠP MÔ HÌNH =====================
# Lưu toàn bộ Pipeline (gồm cả scaler) để khi dùng không cần chuẩn hóa thủ công
joblib.dump(best_model, MODEL_FILE)
print(f"Đã lưu mô hình vào '{MODEL_FILE}'")

# Nạp lại mô hình như khi đưa vào ứng dụng thực tế
loaded_model = joblib.load(MODEL_FILE)
print("Mô hình nạp lại cho kết quả giống hệt:",
      np.array_equal(loaded_model.predict(X_test), y_pred))

# Dự đoán cho một khách hàng mới (dữ liệu cùng thang đo với dữ liệu gốc)
new_customer = pd.DataFrame([[0.5, -1.2, 0.3, 1.0, 2.1, -0.4, 1.5, -0.8]],
                            columns=FEATURES)
pred = loaded_model.predict(new_customer)[0]
proba = loaded_model.predict_proba(new_customer)[0]
print("\nKhách hàng mới:")
print(new_customer.to_string(index=False))
print(f"=> Dự đoán: {LABELS[pred]} (xác suất rời bỏ = {proba[1]:.2%})")

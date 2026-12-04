# =====================================================================
# ASSIGNMENT ITA202 - GIAI ĐOẠN 2
# Tối ưu hóa và Hoàn thiện dự án
#   - Thử nghiệm KNN, Decision Tree, Random Forest
#   - Đóng gói tiền xử lý + mô hình vào Pipeline
#   - Tối ưu siêu tham số bằng GridSearchCV + Cross-Validation (5-fold)
#   - So sánh với mô hình cơ sở (Logistic Regression - Giai đoạn 1)
#   - Lưu mô hình tốt nhất ra file .pkl bằng joblib
# Yêu cầu: chạy ASM.py trước để tạo file WineQT_cleaned.csv
# =====================================================================
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, ConfusionMatrixDisplay)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Đọc dữ liệu sạch & chia train/test GIỐNG HỆT giai đoạn 1 (cùng random_state)
# để việc so sánh với mô hình cơ sở là công bằng
# ---------------------------------------------------------------------
df = pd.read_csv(os.path.join(BASE_DIR, "WineQT_cleaned.csv"))
features = [c for c in df.columns if c != "quality"]
X = df[features]
y = (df["quality"] >= 6).astype(int)  # 1 = ngon, 0 = không ngon

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------
# 7. XÂY DỰNG PIPELINE + 8. GRIDSEARCHCV
# Mỗi pipeline gồm: StandardScaler -> mô hình.
# Scaler nằm TRONG pipeline nên ở mỗi fold của cross-validation nó chỉ được
# fit trên phần train của fold -> không bị rò rỉ dữ liệu.
# ---------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

experiments = {
    "Logistic Regression (cơ sở)": (
        LogisticRegression(max_iter=1000, random_state=42),
        {"model__C": [1.0]},  # giữ nguyên tham số mặc định như giai đoạn 1
    ),
    "KNN": (
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],  # 1 = Manhattan, 2 = Euclid
        },
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {
            "model__max_depth": [3, 5, 7, 10, None],
            "model__min_samples_leaf": [1, 5, 10, 20],
            "model__criterion": ["gini", "entropy"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2"],
        },
    ),
}

results = []
best_estimators = {}
for name, (estimator, param_grid) in experiments.items():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy",
                        n_jobs=-1, return_train_score=True)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    best_estimators[name] = best
    y_pred = best.predict(X_test)
    i = grid.best_index_
    results.append({
        "Mô hình": name,
        "Train acc (CV)": grid.cv_results_["mean_train_score"][i],
        "CV acc": grid.best_score_,
        "Test acc": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
    })
    print(f"\n===== {name} =====")
    print("Tham số tốt nhất:", {k.replace("model__", ""): v for k, v in grid.best_params_.items()})
    print(f"CV accuracy  : {grid.best_score_:.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")

# ---------------------------------------------------------------------
# 9. ĐÁNH GIÁ VÀ SO SÁNH
# ---------------------------------------------------------------------
res = pd.DataFrame(results).set_index("Mô hình")
print("\n===== BẢNG SO SÁNH CÁC MÔ HÌNH =====")
print(res.round(4).to_string())
res.round(4).to_csv(os.path.join(BASE_DIR, "ket_qua_so_sanh.csv"), encoding="utf-8-sig")

# Chọn mô hình cuối cùng theo điểm Cross-Validation (KHÔNG chọn theo tập test
# để tránh "học tủ" tập test). Tập test chỉ dùng để báo cáo kết quả cuối.
best_name = res["CV acc"].idxmax()
final_model = best_estimators[best_name]
base_acc = res.loc["Logistic Regression (cơ sở)", "Test acc"]
best_acc = res.loc[best_name, "Test acc"]
print(f"\n=> Mô hình tốt nhất (theo CV): {best_name}")
print(f"   Test accuracy: {best_acc:.4f} so với mô hình cơ sở {base_acc:.4f} "
      f"({(best_acc - base_acc) * 100:+.2f} điểm %)")

# Nhận xét overfitting: chênh lệch giữa train và CV
print("\nChênh lệch Train - CV (lớn => có dấu hiệu overfitting):")
print((res["Train acc (CV)"] - res["CV acc"]).round(4).to_string())

print(f"\nClassification report - {best_name}:")
print(classification_report(y_test, final_model.predict(X_test),
                            target_names=["Không ngon", "Ngon"]))

# Biểu đồ so sánh accuracy
ax = res[["CV acc", "Test acc"]].plot(kind="bar", figsize=(9, 5), rot=0,
                                     color=["#4C72B0", "#DD8452"])
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Accuracy")
ax.set_title("So sánh mô hình: Cross-Validation vs Test")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "6_so_sanh_mo_hinh.png"))
plt.close()

# Confusion matrix của mô hình tốt nhất
ConfusionMatrixDisplay.from_estimator(
    final_model, X_test, y_test, display_labels=["Không ngon", "Ngon"], cmap="Greens"
)
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "7_confusion_matrix_best.png"))
plt.close()

# Độ quan trọng đặc trưng (nếu mô hình là cây / rừng)
model_step = final_model.named_steps["model"]
if hasattr(model_step, "feature_importances_"):
    imp = pd.Series(model_step.feature_importances_, index=features).sort_values()
    plt.figure(figsize=(8, 5))
    imp.plot(kind="barh", color="seagreen")
    plt.title(f"Độ quan trọng đặc trưng - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "8_feature_importance.png"))
    plt.close()

# ---------------------------------------------------------------------
# 10. ĐÓNG GÓI: lưu Pipeline cuối cùng (gồm cả scaler + mô hình) ra .pkl
# ---------------------------------------------------------------------
model_path = os.path.join(BASE_DIR, "wine_quality_model.pkl")
joblib.dump(final_model, model_path)
print(f"\nĐã lưu mô hình: {model_path}")

# Kiểm tra: nạp lại mô hình và dự đoán thử 1 mẫu rượu mới (dữ liệu thô, chưa chuẩn hóa)
loaded = joblib.load(model_path)
sample = X_test.iloc[[0]]
pred = loaded.predict(sample)[0]
prob = loaded.predict_proba(sample)[0][1]
print("Dự đoán thử với mẫu:")
print(sample.to_string(index=False))
print(f"-> {'Ngon' if pred == 1 else 'Không ngon'} (xác suất ngon = {prob:.2f}), "
      f"nhãn thật: {'Ngon' if y_test.iloc[0] == 1 else 'Không ngon'}")

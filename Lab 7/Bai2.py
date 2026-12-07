# Bài 2: Xây dựng Pipeline hoàn chỉnh
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Tạo dữ liệu giả: 200 mẫu, 5 đặc trưng, 2 lớp
X, y = make_classification(n_samples=200, n_features=5, n_informative=3,
                           n_redundant=0, random_state=42)

# Thay ngẫu nhiên 50 ô (5%) bằng NaN
rng = np.random.default_rng(42)
nan_idx = rng.choice(X.size, size=50, replace=False)
X[np.unravel_index(nan_idx, X.shape)] = np.nan
print("Kích thước dữ liệu:", X.shape)
print("Số giá trị NaN theo từng cột:", np.isnan(X).sum(axis=0))

# Chia Train/Test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Pipeline: điền khuyết -> chuẩn hóa -> Random Forest
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
])

# Huấn luyện Pipeline
pipe.fit(X_train, y_train)

print("\nCác bước trong Pipeline:", list(pipe.named_steps))
print("Giá trị trung bình dùng để điền NaN:", pipe.named_steps["imputer"].statistics_.round(4))

# Kiểm tra dữ liệu sau 2 bước tiền xử lý
X_prep = pipe[:-1].transform(X_train)
print("Số NaN còn lại sau tiền xử lý:", np.isnan(X_prep).sum())

print(f"\nAccuracy trên tập Train: {pipe.score(X_train, y_train):.4f}")
print(f"Accuracy trên tập Test:  {pipe.score(X_test, y_test):.4f}")

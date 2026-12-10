# Bài 2: Khởi tạo Baseline Model với Pipeline
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dữ liệu giống Bài 1
X, y = make_classification(n_samples=1000, n_features=8, n_informative=5,
                           n_redundant=2, weights=[0.7, 0.3], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Pipeline 2 bước: chuẩn hóa -> Logistic Regression (Baseline)
baseline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])

# Huấn luyện và đánh giá sơ bộ
baseline.fit(X_train, y_train)
y_pred = baseline.predict(X_test)

print("Các bước trong Pipeline:", list(baseline.named_steps))
print(f"Accuracy trên tập Train: {baseline.score(X_train, y_train):.4f}")
print(f"Accuracy Baseline trên tập Test: {accuracy_score(y_test, y_pred):.4f}")

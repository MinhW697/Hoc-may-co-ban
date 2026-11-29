# Bài 4: Xây dựng quy trình hoàn chỉnh - Lựa chọn mô hình
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


def evaluate_models(X_train, X_test, y_train, y_test):
    """Huấn luyện và đánh giá Logistic Regression, KNN, Decision Tree.

    Trả về dict {tên mô hình: độ chính xác trên tập kiểm tra}.
    Logistic Regression và KNN được chuẩn hóa dữ liệu (StandardScaler) trong pipeline
    vì nhạy với thang đo; Decision Tree không cần chuẩn hóa.
    """
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = accuracy_score(y_test, model.predict(X_test))
    return results


def report(dataset_name, results):
    print(f"\n=== {dataset_name} ===")
    for name, acc in sorted(results.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {name:<20}: {acc:.4f}")
    best = max(results, key=results.get)
    print(f"  => Mô hình tốt nhất: {best} ({results[best]:.4f})")


if __name__ == "__main__":
    for dataset_name, loader in [("Iris", load_iris), ("Breast Cancer", load_breast_cancer)]:
        data = loader()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
        )
        results = evaluate_models(X_train, X_test, y_train, y_test)
        report(dataset_name, results)

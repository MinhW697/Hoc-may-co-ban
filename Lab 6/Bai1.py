# Bài 1: Nhận biết Overfitting và Underfitting
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

# Tạo dữ liệu giả: hàm sin có nhiễu
np.random.seed(42)
n_samples = 30
X = np.sort(np.random.rand(n_samples))
y = np.sin(2 * np.pi * X) + np.random.randn(n_samples) * 0.15
X = X.reshape(-1, 1)

# Dữ liệu kiểm tra (không nhiễu) để đo sai số tổng quát hóa
X_plot = np.linspace(0, 1, 200).reshape(-1, 1)
y_true = np.sin(2 * np.pi * X_plot).ravel()

degrees = [1, 4, 15]
titles = ["Bậc 1 - Underfitting\n(Bias cao)",
          "Bậc 4 - Good fit",
          "Bậc 15 - Overfitting\n(Variance cao)"]

plt.figure(figsize=(15, 4.5))
for i, (d, title) in enumerate(zip(degrees, titles), start=1):
    model = make_pipeline(PolynomialFeatures(degree=d), LinearRegression())
    model.fit(X, y)

    train_mse = mean_squared_error(y, model.predict(X))
    test_mse = mean_squared_error(y_true, model.predict(X_plot))
    print(f"Bậc {d:2d}: MSE train = {train_mse:.4f} | MSE trên hàm thật = {test_mse:.4f}")

    ax = plt.subplot(1, 3, i)
    ax.plot(X_plot, y_true, "g--", label="Hàm thật sin(2πx)")
    ax.plot(X_plot, model.predict(X_plot), "r-", label=f"Mô hình bậc {d}")
    ax.scatter(X, y, edgecolor="k", label="Dữ liệu")
    ax.set_ylim(-2, 2)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{title}\nMSE train={train_mse:.3f}, test={test_mse:.3f}")
    ax.legend(loc="lower left", fontsize=8)

plt.tight_layout()
plt.savefig("Bai1_overfitting.png", dpi=120)
plt.show()

print("""
Giải thích:
- Bậc 1 (Underfitting - Bias cao): đường thẳng quá đơn giản, không bắt được
  dạng cong của hàm sin -> sai số lớn trên CẢ tập train lẫn dữ liệu mới.
- Bậc 4 (Good fit): đường dự đoán bám sát hàm sin thật, sai số train và test
  đều nhỏ, gần nhau -> cân bằng giữa bias và variance.
- Bậc 15 (Overfitting - Variance cao): đường dự đoán uốn lượn để đi qua gần
  mọi điểm (học cả nhiễu) -> sai số train rất nhỏ nhưng sai số trên dữ liệu
  mới lớn; chỉ cần dữ liệu thay đổi một chút là đường cong thay đổi mạnh.
""")

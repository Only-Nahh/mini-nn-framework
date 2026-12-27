# Mini Neural Network Framework

Đồ án 5 môn Lập trình hướng đối tượng. Mini Neural Network Framework (`mininn`)
là thư viện mạng nơ-ron viết bằng Python và NumPy, hỗ trợ ghép các tầng, tính
đầu ra, lan truyền ngược và cập nhật tham số thông qua bộ tối ưu. Dự án áp dụng
các kiến thức OOP như kế thừa, lớp trừu tượng (ABC), đa hình và Protocol.

## Thành viên và phân công

| Thành viên | Họ và tên | Công việc phụ trách |
| --- | --- | --- |
| A | Lê Anh Tuấn | Lõi tính toán, Tensor, Autograd và các tầng mạng (Layers). |
| B | Triệu Quang Vinh | Mô hình, hàm mất mát, bộ tối ưu, cấu hình, huấn luyện và lưu trữ mô hình. |

## Chức năng tại Mốc 1

| Thành phần | Chức năng đã triển khai |
| --- | --- |
| `Tensor` | Lưu dữ liệu, theo dõi gradient và hỗ trợ autograd cho các phép `+`, `*`, `@`. |
| `Layer`, `TrainableLayer`, `ActivationLayer` | Giao diện và các lớp cơ sở của tầng mạng. |
| `Dense`, `ReLU`, `Sigmoid` | Tầng kết nối đầy đủ và các hàm kích hoạt có forward, backward. |
| `Sequential` | Ghép nhiều tầng, lan truyền xuôi, lan truyền ngược và thu thập tham số. |
| `Loss`, `MSELoss` | Giao diện hàm mất mát và Mean Squared Error (MSE). |
| `Optimizer`, `SGD` | Giao diện bộ tối ưu và cập nhật tham số bằng Gradient Descent. |
| `TrainingConfig` | Cấu hình huấn luyện bất biến với kiểm tra dữ liệu đầu vào. |
| `Callback` | Protocol cho callback sau mỗi epoch. |
| `exceptions.py` | Các lớp ngoại lệ riêng của framework. |

## Cấu trúc dự án

```text
mini-nn-framework/
├── docs/
│   ├── DeXuat.pdf
│   ├── ClassDiagram.png
│   └── ClassDiagram.drawio
├── src/mininn/
│   ├── tensor.py
│   ├── layers/
│   │   ├── base.py
│   │   ├── dense.py
│   │   └── activations.py
│   ├── model.py
│   ├── losses.py
│   ├── optimizers.py
│   ├── config.py
│   ├── protocols.py
│   └── exceptions.py
├── tests/
├── pyproject.toml
└── README.md
```

## Cài đặt

Yêu cầu Python 3.12 trở lên. Chạy các lệnh sau từ thư mục gốc của repo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Trên Windows, kích hoạt môi trường ảo bằng `.venv\Scripts\Activate.ps1`
trong PowerShell. Sau khi cài đặt, NumPy và các công cụ Ruff, Mypy, Pytest,
pytest-cov sẽ có trong môi trường ảo.

## Giao diện `Layer`

Dữ liệu và gradient dùng mảng NumPy kiểu `float64`. Batch có shape
`(số đặc trưng, số mẫu)`. Ví dụ,
`Dense(name=None, in_features=3, out_features=2)` nhận 4 mẫu, mỗi mẫu có 3
đặc trưng. Tầng tính `W @ x + b`, với `W.shape == (2, 3)` và
`b.shape == (2, 1)`.

| Phương thức | Quy ước |
| --- | --- |
| `forward(x)` | Nhận `x` shape `(3, 4)` và trả đầu ra shape `(2, 4)`. |
| `backward(grad)` | Nhận gradient theo đầu ra shape `(2, 4)` và trả gradient theo đầu vào shape `(3, 4)`. |
| `parameters()` | `Dense` trả `[(W, grad_W), (b, grad_b)]`. `grad_W` có shape `(2, 3)` và `grad_b` có shape `(2, 1)`. `ReLU` và `Sigmoid` trả `[]`. |

`parameters()` trả chính các mảng tham số và gradient mà tầng đang dùng để
bộ tối ưu cập nhật tham số trực tiếp.

## Ví dụ sử dụng

Ví dụ thực hiện một bước huấn luyện mạng gồm hai tầng `Dense` và một tầng
`Sigmoid`. Cố định seed để kết quả có thể tái lập.

```python
import numpy as np

from mininn.layers.activations import Sigmoid
from mininn.layers.dense import Dense
from mininn.losses import MSELoss
from mininn.model import Sequential
from mininn.optimizers import SGD

x = np.array([[1.0, 2.0], [3.0, 4.0]])
y = np.array([[0.0, 1.0]])

model = Sequential([
    Dense(name = None, in_features = 2, out_features = 3, seed = 42),
    Sigmoid(),
    Dense(name = None, in_features = 3, out_features = 1, seed = 43),
])
loss_function = MSELoss()
optimizer = SGD(lr = 0.01)

# Forward và tính loss trước khi cập nhật
prediction = model.forward(x)
loss_before = loss_function.forward(prediction, y)

# Backward và cập nhật tham số
gradient = loss_function.backward(prediction, y)
model.backward(gradient)
optimizer.step(model.parameters())

# Tính lại loss sau khi cập nhật
loss_after = loss_function.forward(model.forward(x), y)

print(f"Loss before: {loss_before:.6f}")
print(f"Loss after:  {loss_after:.6f}")
```

Kết quả ví dụ cho thấy loss giảm sau một bước cập nhật.

```text
Loss before: 0.248823
Loss after:  0.248623
```

### Ví dụ tính gradient với `Tensor`

Tính đạo hàm của biểu thức `y = x * x + 3` tại `x = 2` bằng autograd.

```python
from mininn.tensor import Tensor

x = Tensor(2.0, requires_grad = True)
y = x * x + 3.0
y.backward()

print(y.data)  # 7.0
print(x.grad)  # 4.0
```

`backward()` truyền gradient qua đồ thị tính toán. Kết quả đạo hàm được
lưu trong `x.grad`.

## Kiểm thử

Chạy các lệnh sau trong môi trường ảo đã được kích hoạt.

```bash
ruff check .
mypy --strict src
pytest
```

Kiểm tra kiểu dữ liệu của cả mã nguồn và test, đồng thời đo độ bao phủ kiểm thử.

```bash
mypy --strict src tests
pytest --cov=src --cov-report=term-missing
```

Bộ test bao gồm kiểm thử hàm mất mát, SGD, cấu hình huấn luyện, Callback và
khả năng huấn luyện một bước với mô hình một tầng hoặc nhiều tầng. Các test
chạy offline và sử dụng seed cố định cho những phép khởi tạo ngẫu nhiên.

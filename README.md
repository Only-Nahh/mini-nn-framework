# Mini Neural Network Framework

Thư viện mạng nơ-ron nhỏ viết bằng Python và NumPy. Thành viên A phụ trách các tầng và `Tensor`, còn thành viên B phụ trách ghép tầng, hàm mất mát, bộ tối ưu và vòng huấn luyện.

## Cài đặt và kiểm tra

Yêu cầu Python 3.12 trở lên. Chạy các lệnh sau từ thư mục gốc của repo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Sau khi sửa mã nguồn, chạy:

```bash
ruff check .
mypy --strict src
pytest
```

## Giao diện `Layer` dự kiến

Dữ liệu và gradient dùng mảng NumPy. Batch có shape
`(số đặc trưng, số mẫu)`. Ví dụ `Dense(3, 2)` nhận 4 mẫu,
mỗi mẫu có 3 đặc trưng. Tầng tính `W @ x + b`, với
`W.shape == (2, 3)` và `b.shape == (2, 1)`.

| Phương thức | Quy ước đề xuất |
|---|---|
| `forward(x)` | Nhận `x` shape `(3, 4)` và trả đầu ra shape `(2, 4)`. |
| `backward(grad_output)` | Nhận gradient theo đầu ra shape `(2, 4)` và trả gradient theo đầu vào shape `(3, 4)`. |
| `parameters()` | `Dense` trả `[(W, grad_W), (b, grad_b)]`. `grad_W` có shape `(2, 3)` và `grad_b` có shape `(2, 1)`. `ReLU` trả `[]`. |

`parameters()` trả chính các mảng tham số mà tầng đang dùng để bộ tối ưu cập nhật trực tiếp.
# Simple AI Project

Mẫu project AI đơn giản nhưng đúng chuẩn nghiên cứu, được thiết kế để làm quen với quy trình phát triển và huấn luyện mô hình:
`GitHub` -> `Clone trên Colab` -> `Mount Google Drive` -> `Chạy train` -> `Lưu checkpoint`.

## 1. Cấu trúc Project
```text
simple-ai-project/
│
├── data/
│   └── sample.csv       # Dữ liệu mẫu (x, y) với quan hệ y = 2x
│
├── models/
│   └── model.py         # Định nghĩa SimpleModel (Linear Layer)
│
├── utils/
│   └── dataset.py       # Custom PyTorch Dataset để tải dữ liệu từ CSV
│
├── outputs/             # Chứa checkpoint kết quả sau khi train
│
├── train.py             # Script chạy huấn luyện mô hình
├── requirements.txt     # Các thư viện cần thiết
├── README.md            # Hướng dẫn sử dụng này
└── .gitignore           # Bỏ qua các file không cần đẩy lên GitHub
```

## 2. Hướng dẫn chạy Local (Máy cá nhân)

Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

Chạy chương trình huấn luyện mô hình:
```bash
python train.py
```

Sau khi chạy xong, mô hình sẽ được lưu tại `outputs/model.pt`.

---

## 3. Hướng dẫn chạy trên Google Colab & Google Drive

### Bước 1: Mount Google Drive vào Colab
```python
from google.colab import drive
drive.mount('/content/drive')
```

### Bước 2: Clone project vào Drive
```python
%cd /content/drive/MyDrive
!git clone https://github.com/USERNAME/simple-ai-project.git
```

### Bước 3: Di chuyển vào thư mục dự án và cài đặt
```python
%cd /content/drive/MyDrive/simple-ai-project
!pip install -r requirements.txt
```

### Bước 4: Chạy huấn luyện mô hình
```python
!python train.py
```

### Bước 5: Tự động lưu Checkpoint lên Drive
Nếu muốn checkpoint được lưu trực tiếp vào thư mục Google Drive cố định, hãy sửa phần cuối của `train.py` thành:
```python
import os
os.makedirs("/content/drive/MyDrive/checkpoints", exist_ok=True)
torch.save(model.state_dict(), "/content/drive/MyDrive/checkpoints/model.pt")
```

# Multimedia Search Service

Dịch vụ tìm kiếm hình ảnh tương đồng (Multimedia Image Search API) được xây dựng bằng FastAPI, sử dụng mô hình OpenAI CLIP (ViT-B/32) để trích xuất đặc trưng vector và ChromaDB để lưu trữ, truy vấn vector theo độ tương đồng cosine. Hệ thống kết hợp tiền xử lý tách nền tự động với `rembg` và đồng bộ dữ liệu thiết bị/phòng từ MySQL.

## Kiến trúc và Công nghệ

- **Framework API**: FastAPI, Uvicorn
- **Trích xuất đặc trưng (Feature Extraction)**: PyTorch, OpenAI CLIP (`ViT-B/32`)
- **Vector Database**: ChromaDB (hỗ trợ tìm kiếm theo không gian `cosine`)
- **Tiền xử lý ảnh**: Pillow, `pillow-avif`, `rembg` (tách nền tự động cho ảnh có nền phức tạp)
- **Cơ sở dữ liệu quan hệ**: MySQL (`pymysql`) để lấy thông tin tên thiết bị (`devices`) và phòng (`rooms`)
- **Triển khai & CI/CD**: Docker, Kubernetes (`manifest/`), Jenkins (`Jenkinsfile`)

## Cấu trúc thư mục

```text
multimedia-search-service/
├── main.py                     # Khởi tạo FastAPI app và endpoint /api/search-image
├── feature_extractor.py        # Class FeatureExtractor sử dụng CLIP ViT-B/32
├── database.py                 # Class ImageDatabase quản lý ChromaDB
├── indexer_db.py               # Script đánh chỉ mục toàn bộ ảnh từ MySQL vào ChromaDB
├── incremental_indexer.py      # Script đồng bộ tăng cường (incremental sync) từ MySQL
├── requirements.txt            # Danh sách các thư viện Python cần thiết
├── Dockerfile                  # Cấu hình build Docker image (port 8005)
├── Jenkinsfile                 # Pipeline CI/CD build và deploy lên Kubernetes
├── update_images_scripts.sh    # Script cập nhật image tag trong Kubernetes manifest
├── manifest/                   # Các file cấu hình Kubernetes
└── flow.drawio                 # Sơ đồ luồng hoạt động của hệ thống
```

## Luồng xử lý tìm kiếm (`/api/search-image`)

1. Nhận ảnh tải lên (`file`) và số lượng kết quả mong muốn (`top_k`, mặc định là 5).
2. Kiểm tra độ đơn giản của nền ảnh (`is_background_simple`):
   - Nếu nền đơn giản (trắng/đồng nhất): trích xuất vector trực tiếp từ ảnh gốc.
   - Nếu nền phức tạp: sử dụng `rembg` để tách nền, cắt sát đối tượng, đưa vào khung vuông nền trắng và kết hợp vector theo tỷ lệ 40% ảnh gốc + 60% ảnh đã tách nền (Ensemble Fusion), sau đó chuẩn hóa L2.
3. Truy vấn `pool_size = max(50, top_k * 10)` kết quả gần nhất từ ChromaDB.
4. Áp dụng ưu tiên khoảng cách cho các kết quả có cùng `db_id` với kết quả tốt nhất nếu khoảng cách nhỏ hơn `0.25`.
5. Kết nối MySQL để ánh xạ `db_id` và `type` (`device` hoặc `room`) sang tên hiển thị (`device_name`).

## Cài đặt và Chạy cục bộ

### 1. Yêu cầu hệ thống

- Python 3.11+
- MySQL server (chứa các bảng `devices`, `rooms` và dữ liệu ảnh)

### 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

Lưu ý: Một số thư viện bổ sung được sử dụng trong mã nguồn như `pymysql`, `rembg`, `pillow-avif-plugin`, `requests`, và `clip` (OpenAI CLIP) cần được cài đặt nếu chưa có trong `requirements.txt`.

### 3. Cấu hình biến môi trường

Tạo file `.env` tại thư mục gốc với các thông số kết nối MySQL:

```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=your_user
DB_PASSWORD=your_password
DB_NAME=your_database
```

### 4. Đánh chỉ mục dữ liệu (Indexing)

- Đánh chỉ mục lại toàn bộ từ MySQL (xóa dữ liệu vector cũ):
  ```bash
  python indexer_db.py
  ```
- Đồng bộ tăng cường (chỉ thêm/cập nhật thay đổi):
  ```bash
  python incremental_indexer.py
  ```

### 5. Khởi chạy API Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8005
```

Hoặc chạy trực tiếp:

```bash
python main.py
```

## Chạy bằng Docker

Build Docker image:

```bash
docker build -t multimedia-search-service .
```

Chạy container:

```bash
docker run -d -p 8005:8005 --env-file .env --name multimedia-search-service multimedia-search-service
```

## API Endpoint

### `POST /api/search-image`

Tìm kiếm các hình ảnh tương đồng nhất.

- **Request** (`multipart/form-data`):
  - `file`: File hình ảnh cần tìm kiếm (bắt buộc).
  - `top_k`: Số lượng kết quả trả về (tùy chọn, mặc định `5`).
- **Response** (`application/json`):
  ```json
  {
    "success": true,
    "results": [
      {
        "distance": 0.1234,
        "image_path": "...",
        "metadata": {
          "db_id": 1,
          "type": "device"
        },
        "device_name": "Tên thiết bị"
      }
    ]
  }
  ```

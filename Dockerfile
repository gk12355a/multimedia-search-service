# Sử dụng Python 3.11 slim
FROM python:3.11-slim

WORKDIR /app

# Cài đặt build-essential để compile thư viện C++ cho ChromaDB và thao tác dữ liệu
# Kèm theo thư viện libgl1, libglib2.0-0 phòng trường hợp bạn dùng các framework image (cv2) phía dưới
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Tận dụng cache Docker
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Đảm bảo phân quyền cho phép service ghi DB và mount file nội bộ
RUN mkdir -p /app/chroma_db /app/data && chmod 777 /app/chroma_db /app/data

EXPOSE 8005

# Khởi chạy service trên port 8005
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8005"]

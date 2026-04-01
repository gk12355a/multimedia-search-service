import os
import requests
import pymysql
from PIL import Image
import pillow_avif
from io import BytesIO
import warnings

warnings.filterwarnings("ignore")

from feature_extractor import FeatureExtractor
from database import ImageDatabase
from dotenv import load_dotenv

load_dotenv()

# Database Config
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "192.168.23.11"),
    "port": int(os.getenv("DB_PORT", 6033)),
    "user": os.getenv("DB_USER", "dtkien5"),
    "password": os.getenv("DB_PASSWORD", "Kien2005@gym"),
    "database": os.getenv("DB_NAME", "db2026_03_25"),
}


def download_image(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert("RGB")
        return img
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return None


def main():
    print("Initializing Feature Extractor (ResNet50)...")
    extractor = FeatureExtractor()

    print("Initializing Image Database (ChromaDB)...")
    db = ImageDatabase()

    print("Clearing existing vector data...")
    try:
        # Get all existing IDs
        existing_data = db.collection.get()
        if existing_data and existing_data["ids"]:
            db.collection.delete(ids=existing_data["ids"])
            print(f"Deleted {len(existing_data['ids'])} existing vectors.")
    except Exception as e:
        print(f"Error clearing vector data: {e}")

    count = 0
    try:
        connection = pymysql.connect(**DB_CONFIG)
        cursor = connection.cursor()
        print("Connected to MySQL successfully.")

        # 1. Index Device Images (Sử dụng INNER JOIN để loại bỏ ảnh rác)
        print("\n--- Indexing Device Images ---")
        cursor.execute("""
            SELECT di.device_id, di.image_url 
            FROM device_images di 
            INNER JOIN devices d ON di.device_id = d.id 
            WHERE di.image_url IS NOT NULL
        """)
        for row in cursor.fetchall():
            db_id = row[0]
            url = row[1]
            print(f"Processing device_id={db_id}, url={url}")

            img = download_image(url)
            if img:
                features = extractor.extract_feature(img)
                # Sử dụng hash(url) để tạo ID đồng nhất với luồng Incremental Sync
                vector_id = f"device_{db_id}_{abs(hash(url)) % 100000}"
                metadata = {
                    "type": "device",
                    "db_id": int(db_id),
                    "url": url,
                    "image_path": url,
                }
                # Truyền doc_id=vector_id vào hàm
                db.add_image(
                    feature_vector=features,
                    image_path=url,
                    metadata=metadata,
                    doc_id=vector_id,
                )
                count += 1

        # 2. Index Room Images (Sử dụng INNER JOIN để loại bỏ ảnh rác)
        print("\n--- Indexing Room Images ---")
        cursor.execute("""
            SELECT ri.room_id, ri.image_url 
            FROM room_images ri 
            INNER JOIN rooms r ON ri.room_id = r.id 
            WHERE ri.image_url IS NOT NULL
        """)
        for row in cursor.fetchall():
            db_id = row[0]
            url = row[1]
            print(f"Processing room_id={db_id}, url={url}")

            img = download_image(url)
            if img:
                features = extractor.extract_feature(img)
                # Sử dụng hash(url) để tạo ID đồng nhất
                vector_id = f"room_{db_id}_{abs(hash(url)) % 100000}"
                metadata = {
                    "type": "room",
                    "db_id": int(db_id),
                    "url": url,
                    "image_path": url,
                }
                # Truyền doc_id=vector_id vào hàm
                db.add_image(
                    feature_vector=features,
                    image_path=url,
                    metadata=metadata,
                    doc_id=vector_id,
                )
                count += 1

    except Exception as e:
        print(f"Database/Indexing Error: {e}")
    finally:
        if "connection" in locals() and connection.open:
            connection.close()

    print(
        f"\nIndexing finished! Successfully indexed {count} valid images from MySQL DB."
    )


if __name__ == "__main__":
    main()

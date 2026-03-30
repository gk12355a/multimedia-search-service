import os
import requests
import pymysql
from PIL import Image
import pillow_avif
from io import BytesIO
import uuid
import warnings
warnings.filterwarnings('ignore')

from feature_extractor import FeatureExtractor
from database import ImageDatabase
from dotenv import load_dotenv

load_dotenv()

# Database Config
DB_CONFIG = {
    'host': os.getenv('DB_HOST', '192.168.23.11'),
    'port': int(os.getenv('DB_PORT', 6033)),
    'user': os.getenv('DB_USER', 'dtkien5'),
    'password': os.getenv('DB_PASSWORD', 'Kien2005@gym'),
    'database': os.getenv('DB_NAME', 'db2026_03_25'),
}

def download_image(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert('RGB')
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
        
        # 1. Index Device Images
        print("\n--- Indexing Device Images ---")
        cursor.execute("SELECT device_id, image_url FROM device_images WHERE image_url IS NOT NULL")
        for row in cursor.fetchall():
            db_id = row[0]
            url = row[1]
            print(f"Processing device_id={db_id}, url={url}")
            
            img = download_image(url)
            if img:
                features = extractor.extract_feature(img)
                # Create a unique ID for Chroma using UUID
                vector_id = f"device_{db_id}_{uuid.uuid4().hex[:8]}"
                metadata = {
                    "type": "device",
                    "db_id": int(db_id),
                    "url": url
                }
                db.add_image(feature_vector=features, image_path=url, metadata=metadata)
                count += 1
                
        # 2. Index Room Images
        print("\n--- Indexing Room Images ---")
        cursor.execute("SELECT room_id, image_url FROM room_images WHERE image_url IS NOT NULL")
        for row in cursor.fetchall():
            db_id = row[0]
            url = row[1]
            print(f"Processing room_id={db_id}, url={url}")
            
            img = download_image(url)
            if img:
                features = extractor.extract_feature(img)
                vector_id = f"room_{db_id}_{uuid.uuid4().hex[:8]}"
                metadata = {
                    "type": "room",
                    "db_id": int(db_id),
                    "url": url
                }
                db.add_image(feature_vector=features, image_path=url, metadata=metadata)
                count += 1
                
    except Exception as e:
        print(f"Database/Indexing Error: {e}")
    finally:
        if 'connection' in locals() and connection.open:
            connection.close()
            
    print(f"\nIndexing finished! Successfully indexed {count} images from the real MySQL DB.")

if __name__ == "__main__":
    main()

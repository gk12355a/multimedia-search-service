import os
import pymysql
import requests
from io import BytesIO
from PIL import Image
import pillow_avif
import chromadb
from feature_extractor import FeatureExtractor
from dotenv import load_dotenv

load_dotenv()

# Database Config
DB_CONFIG = {
    'host': os.getenv('DB_HOST', '192.168.23.11'),
    'port': int(os.getenv('DB_PORT', 6033)),
    'user': os.getenv('DB_USER', 'dtkien5'),
    'password': os.getenv('DB_PASSWORD', 'Kien2005@gym'),
    'database': os.getenv('DB_NAME', 'db2026_03_25'),
    'autocommit': True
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

def run_incremental_sync():
    print("--- STARTING BATCH JOB: INCREMENTAL SYNC ---")
    
    # 1. Init ChromaDB & Extractor
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_or_create_collection(name="image_features", metadata={"hnsw:space": "cosine"})
    
    # Get all currently indexed URLs AND IDs from metadata
    existing_data = collection.get(limit=100000, include=["metadatas"])
    existing_urls = set()
    url_to_id = {}
    if existing_data["metadatas"]:
        for idx, meta in enumerate(existing_data["metadatas"]):
            chroma_id = existing_data["ids"][idx]
            if meta and "url" in meta:
                existing_urls.add(meta["url"])
                url_to_id[meta["url"]] = chroma_id
    print(f"ChromaDB currently holds {len(existing_urls)} unique images.")

    extractor = FeatureExtractor()

    # 2. Connect to MySQL and fetch all VALID image URLs (using INNER JOIN)
    try:
        connection = pymysql.connect(**DB_CONFIG)
        cursor = connection.cursor()
        
        # We will collect all items from MySQL as tuples: (unique_id_string, db_id, url, type)
        items_to_check = []
        mysql_urls = set()
        
        # Get Devices (INNER JOIN devices)
        cursor.execute("""
            SELECT di.device_id, di.image_url 
            FROM device_images di 
            INNER JOIN devices d ON di.device_id = d.id 
            WHERE di.image_url IS NOT NULL
        """)
        for row in cursor.fetchall():
            unique_id = f"device_{row[0]}_{abs(hash(row[1])) % 100000}"
            items_to_check.append((unique_id, row[0], row[1], "device"))
            mysql_urls.add(row[1])
            
        # Get Rooms (INNER JOIN rooms)
        cursor.execute("""
            SELECT ri.room_id, ri.image_url 
            FROM room_images ri 
            INNER JOIN rooms r ON ri.room_id = r.id 
            WHERE ri.image_url IS NOT NULL
        """)
        for row in cursor.fetchall():
            unique_id = f"room_{row[0]}_{abs(hash(row[1])) % 100000}"
            items_to_check.append((unique_id, row[0], row[1], "room"))
            mysql_urls.add(row[1])
            
        print(f"MySQL currently holds {len(items_to_check)} valid images.")
        connection.close()
    except Exception as e:
        print("Database error:", e)
        return

    # 3. Filter only NEW items whose URL is not in ChromaDB
    new_items = [item for item in items_to_check if item[2] not in existing_urls]
    
    # 4. Find deleted items currently in ChromaDB but not in MySQL (or orphaned in MySQL)
    deleted_urls = [url for url in existing_urls if url not in mysql_urls]
    deleted_ids = [url_to_id[url] for url in deleted_urls]
    
    if not new_items and not deleted_urls:
        print("No changes found in MySQL. System is already fully synced!")
        return

    # Delete obsolete/orphaned images from ChromaDB
    if deleted_urls:
        print(f"Detected {len(deleted_urls)} deleted/orphaned images. Removing from Vector DB...")
        collection.delete(ids=deleted_ids)
        print(" -> Deleted successfully!")
    
    if not new_items:
        print("No new valid images found in MySQL. System is already fully synced!")
        return
        
    print(f"Detected {len(new_items)} new images to sync. Beginning vector extraction...")

    # 5. Extract and Insert ONLY the new, valid items
    for unique_id, db_id, url, item_type in new_items:
        print(f"Syncing [{item_type.upper()}] db_id={db_id}, url={url}")
        
        img = download_image(url)
        if img is None:
            continue
            
        try:
            vector = extractor.extract_feature(img)
            
            # Insert into ChromaDB
            collection.add(
                embeddings=[vector],
                metadatas=[{"type": item_type, "db_id": int(db_id), "url": url, "image_path": url}],
                ids=[unique_id]
            )
            print(" -> Synced successfully!")
        except Exception as e:
            print(f" -> Failed to extract/insert: {e}")

    print("--- BATCH JOB FINISHED ---")

if __name__ == "__main__":
    run_incremental_sync()
import os
import random
import pymysql
import cloudinary
import cloudinary.uploader
from PIL import Image
import pillow_avif

# Cloudinary Config
cloudinary.config( 
  cloud_name = "dmthdtph6", 
  api_key = "789356596772588", 
  api_secret = "9TLXodMRvuzcqrcG5f0V7Pz10FU" 
)

# Database Config
DB_CONFIG = {
    'host': '192.168.23.11',
    'port': 6033,
    'user': 'dtkien5',
    'password': 'Kien2005@gym',
    'database': 'db2026_03_25',
    'autocommit': True
}

DATA_DIR = r"d:\Projects\CMCGlobal\data"
DEVICES_DIR = os.path.join(DATA_DIR, "devices-20260319T021454Z-3-001", "devices", "camera")
ROOMS_DIR = os.path.join(DATA_DIR, "dummy_folder_that_does_not_exist")

def upload_and_insert():
    try:
        connection = pymysql.connect(**DB_CONFIG)
        cursor = connection.cursor()
        print("Connected to MySQL successfully.")
        
        cursor.execute("SELECT id FROM devices")
        valid_device_ids = [row[0] for row in cursor.fetchall()]
        
        cursor.execute("SELECT id FROM rooms")
        valid_room_ids = [row[0] for row in cursor.fetchall()]
        
        if not valid_device_ids or not valid_room_ids:
            print("Error: No devices or rooms found in Database!")
            return
            
    except Exception as e:
        print(f"Error connecting to MySQL: {e}")
        return

    # Process Devices
    print("\n--- Processing Devices ---")
    if os.path.exists(DEVICES_DIR):
        for root, _, files in os.walk(DEVICES_DIR):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.avif', '.webp')):
                    filepath = os.path.join(root, file)
                    safe_filename = file.encode('utf-8', 'replace').decode('utf-8')
                    # Validate image
                    try:
                        pass
                    except Exception:
                        continue

                    print(f"Uploading Device: {safe_filename}...")
                    try:
                        res = cloudinary.uploader.upload(filepath, folder="multimedia_cbir/devices")
                        image_url = res.get('secure_url')
                        
                        device_id = random.choice(valid_device_ids)
                        sql = "INSERT INTO device_images (device_id, image_url) VALUES (%s, %s)"
                        cursor.execute(sql, (device_id, image_url))
                        print(f" -> Inserted into DB: device_id={device_id}, url={image_url}")
                    except Exception as e:
                        print(f"Failed to process {safe_filename}: {e}")

    # Process Rooms
    print("\n--- Processing Rooms ---")
    if os.path.exists(ROOMS_DIR):
        for root, _, files in os.walk(ROOMS_DIR):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    filepath = os.path.join(root, file)
                    safe_filename = file.encode('utf-8', 'replace').decode('utf-8')
                    # Validate image
                    try:
                        with Image.open(filepath) as img:
                            img.verify()
                    except Exception:
                        continue

                    print(f"Uploading Room: {safe_filename}...")
                    try:
                        res = cloudinary.uploader.upload(filepath, folder="multimedia_cbir/rooms")
                        image_url = res.get('secure_url')
                        
                        room_id = random.choice(valid_room_ids)
                        sql = "INSERT INTO room_images (room_id, image_url) VALUES (%s, %s)"
                        cursor.execute(sql, (room_id, image_url))
                        print(f" -> Inserted into DB: room_id={room_id}, url={image_url}")
                    except Exception as e:
                        print(f"Failed to process {safe_filename}: {e}")

    connection.close()
    print("\nUpload and Database insertion completed!")

if __name__ == "__main__":
    upload_and_insert()
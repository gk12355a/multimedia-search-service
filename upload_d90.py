import os
import pymysql
import cloudinary
import cloudinary.uploader

cloudinary.config( 
  cloud_name = "dmthdtph6", 
  api_key = "789356596772588", 
  api_secret = "9TLXodMRvuzcqrcG5f0V7Pz10FU" 
)

DB_CONFIG = {
    'host': '192.168.23.11',
    'port': 6033,
    'user': 'dtkien5',
    'password': 'Kien2005@gym',
    'database': 'db2026_03_25',
    'autocommit': True
}

D90_DIR = r"d:\Projects\CMCGlobal\data\devices-20260319T021454Z-3-001\devices\camera\canon_D90"
conn = pymysql.connect(**DB_CONFIG)
cursor = conn.cursor()

# We will assign all these 9 images to device_id = 90
target_device = 90

print("Uploading Canon D90 images directly...")
for file in sorted(os.listdir(D90_DIR)):
    if file.endswith('.avif'):
        filepath = os.path.join(D90_DIR, file)
        try:
            print(f"Uploading {file}...")
            res = cloudinary.uploader.upload(filepath, folder="multimedia_cbir/devices")
            img_url = res.get('secure_url')
            cursor.execute("INSERT INTO device_images (device_id, image_url) VALUES (%s, %s)", (target_device, img_url))
            print(f" -> DB Insert success: {img_url}")
        except Exception as e:
            print(f"FAILED {file}: {e}")

conn.close()
print("Done!")

import pymysql

DB_CONFIG = {
    'host': '192.168.23.11',
    'port': 6033,
    'user': 'dtkien5',
    'password': 'Kien2005@gym',
    'database': 'db2026_03_25',
    'autocommit': True
}

try:
    conn = pymysql.connect(**DB_CONFIG)
    cursor = conn.cursor()
    
    # 1. Choose a target device ID. Let's pick an existing Canon D90 device_id if it exists, or just use ID 6.
    # The image URL for Canon D90 contains "cn-3616c002"
    cursor.execute("SELECT device_id, image_url FROM device_images WHERE image_url LIKE '%cn-3616c002%'")
    rows = cursor.fetchall()
    print(f"Found {len(rows)} Canon D90 images scattered across DB.")
    
    if len(rows) > 0:
        target_device_id = 90
        print(f"Updating all 9 angles to belong to SAME device_id = {target_device_id}")
        
        cursor.execute("UPDATE device_images SET device_id = %s WHERE image_url LIKE '%cn-3616c002%'", (target_device_id,))
        print(f"Successfully moved {len(rows)} URLs to Device {target_device_id}")
            
except Exception as e:
    print("Error:", e)
finally:
    if 'conn' in locals():
        conn.close()

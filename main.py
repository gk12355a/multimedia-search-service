from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os
import io
import pymysql
import numpy as np
from PIL import Image
import pillow_avif
from rembg import remove
from feature_extractor import FeatureExtractor
from database import ImageDatabase
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "192.168.23.11"),
    "port": int(os.getenv("DB_PORT", 6033)),
    "user": os.getenv("DB_USER", "dtkien5"),
    "password": os.getenv("DB_PASSWORD", "Kien2005@gym"),
    "database": os.getenv("DB_NAME", "db2026_03_25"),
}

extractor = FeatureExtractor()
db = ImageDatabase(db_path="./chroma_db")


def is_background_simple(image_pil):
    img_gray = image_pil.convert("L")
    img_array = np.array(img_gray)
    h, w = img_array.shape

    thickness = 10
    top = img_array[0:thickness, :].flatten()
    bottom = img_array[h - thickness : h, :].flatten()
    left = img_array[:, 0:thickness].flatten()
    right = img_array[:, w - thickness : w].flatten()

    border_pixels = np.concatenate([top, bottom, left, right])

    std_dev = np.std(border_pixels)
    mean_val = np.mean(border_pixels)

    if std_dev < 5 and mean_val > 240:
        return True
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"API Started. ChromaDB vectors: {db.get_count()}")
    yield
    print("API Shutting down")


app = FastAPI(title="Multimedia Image Search API", version="2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/images", StaticFiles(directory=r"d:\Projects\CMCGlobal\data"), name="images"
)


@app.post("/api/search-image")
async def search_image(file: UploadFile = File(...), top_k: int = Form(5)):
    try:
        contents = await file.read()
        raw_image = Image.open(io.BytesIO(contents)).convert("RGB")

        final_image = raw_image

        if not is_background_simple(raw_image):
            print("Processing with Rembg...")
            clean_image = remove(raw_image)

            if clean_image.mode == "RGBA":
                alpha_channel = clean_image.split()[3]
                alpha_array = np.array(alpha_channel)
                kept_pixels = np.count_nonzero(alpha_array > 50)
                total_pixels = alpha_array.size
                kept_ratio = kept_pixels / total_pixels

                if kept_ratio < 0.05:
                    print("Fallback to raw image")
                    final_image = raw_image
                else:
                    bbox = alpha_channel.getbbox()
                    if bbox:
                        clean_image = clean_image.crop(bbox)

                    max_dim = max(clean_image.size)
                    square_bg = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))

                    paste_x = (max_dim - clean_image.width) // 2
                    paste_y = (max_dim - clean_image.height) // 2

                    square_bg.paste(
                        clean_image, (paste_x, paste_y), mask=clean_image.split()[3]
                    )
                    final_image = square_bg
            else:
                final_image = clean_image.convert("RGB")
        else:
            print("Background simple, skipped Rembg")

        vector_raw = np.array(extractor.extract_feature(raw_image))

        if final_image is not raw_image:
            print("Applying Ensemble Fusion")
            vector_clean = np.array(extractor.extract_feature(final_image))
            combined_vector = (vector_raw * 0.4) + (vector_clean * 0.6)
            feature_vector = (
                combined_vector / np.linalg.norm(combined_vector)
            ).tolist()
        else:
            feature_vector = vector_raw.tolist()

        pool_size = max(50, top_k * 10)
        raw_results = db.search_similar(query_vector=feature_vector, top_k=pool_size)

        if raw_results:
            best_match = raw_results[0]
            best_metadata = best_match.get("metadata") or {}
            best_db_id = best_metadata.get("db_id")

            if best_db_id is not None and best_match.get("distance", 1.0) < 0.25:
                for res in raw_results:
                    res_metadata = res.get("metadata") or {}
                    if res_metadata.get("db_id") == best_db_id:
                        res["distance"] *= 0.5

            raw_results.sort(key=lambda x: x["distance"])

        results = raw_results[:top_k]

        connection = None
        try:
            connection = pymysql.connect(**DB_CONFIG)
            cursor = connection.cursor(pymysql.cursors.DictCursor)

            for res in results:
                meta = res.get("metadata", {})
                db_id = meta.get("db_id")
                item_type = meta.get("type")

                if db_id is not None:
                    if item_type == "device":
                        cursor.execute(
                            "SELECT name FROM devices WHERE id = %s", (db_id,)
                        )
                    elif item_type == "room":
                        cursor.execute("SELECT name FROM rooms WHERE id = %s", (db_id,))
                    else:
                        cursor.execute(
                            "SELECT name FROM devices WHERE id = %s", (db_id,)
                        )

                    row = cursor.fetchone()
                    res["device_name"] = row["name"] if row else f"(ID: {db_id})"
                else:
                    res["device_name"] = "Unknown"

        except Exception as db_err:
            print(f"MySQL Error: {db_err}")
            for res in results:
                if "device_name" not in res:
                    db_id = res.get("metadata", {}).get("db_id", "Unknown")
                    res["device_name"] = f"(ID: {db_id})"
        finally:
            if connection and connection.open:
                connection.close()

        return JSONResponse(content={"success": True, "results": results})

    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8005, reload=False)

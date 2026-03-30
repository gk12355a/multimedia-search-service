from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import io
from PIL import Image
import pillow_avif

from feature_extractor import FeatureExtractor
from database import ImageDatabase

app = FastAPI(title="Multimedia Image Search API", version="1.0")

# Allow requests from React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For production, restrict to actual frontend domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/images", StaticFiles(directory=r"d:\Projects\CMCGlobal\data"), name="images")

# Initialize deep learning model and database
extractor = FeatureExtractor()
db = ImageDatabase(db_path="./chroma_db")

@app.on_event("startup")
async def startup_event():
    print(f"API Started. DB has {db.get_count()} images indexed.")

@app.post("/api/search-image")
async def search_image(file: UploadFile = File(...), top_k: int = Form(5)):
    """
    Search for similar images.
    Takes an image file and returns the top_k most similar images from the DB.
    """
    try:
        # Read the uploaded file into a PIL Image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Extract features
        feature_vector = extractor.extract_feature(image)
        
        # Search the database using the query vector
        # Fetch an oversized pool (top_k * 10) to ensure we capture other angles of the same device
        pool_size = max(50, top_k * 10)
        raw_results = db.search_similar(query_vector=feature_vector, top_k=pool_size)
        
        if raw_results:
            # Pseudo-Relevance Feedback: Instance-Level Boosting
            # The top 1 result is the strongest visual match (often the exact image).
            # We extract its db_id and artificially boost all other images in the pool sharing this db_id.
            best_match = raw_results[0]
            best_metadata = best_match.get('metadata') or {}
            best_db_id = best_metadata.get('db_id')
            
            # Confidence Threshold: Only boost if the top match is nearly identical (distance < 0.05)
            # This prevents amplifying wrong semantic classes when the top match is just a random guess.
            if best_db_id is not None and best_match.get('distance', 1.0) < 0.25:
                for res in raw_results:
                    res_metadata = res.get('metadata') or {}
                    if res_metadata.get('db_id') == best_db_id:
                        # Gently boost the rank by halving the distance instead of forcing it to 0.
                        res['distance'] *= 0.8  
            
            # Re-sort results by the newly boosted distances
            raw_results.sort(key=lambda x: x['distance'])
            
        # Format results to top_k
        results = raw_results[:top_k]
        
        return JSONResponse(content={
            "success": True,
            "results": results
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run server on port 8005 to avoid conflict
    uvicorn.run(app, host="0.0.0.0", port=8005)

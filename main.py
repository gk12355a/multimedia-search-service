from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import io
from PIL import Image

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
        results = db.search_similar(query_vector=feature_vector, top_k=top_k)
        
        # Format results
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

import os
import argparse
from PIL import Image
from feature_extractor import FeatureExtractor
from database import ImageDatabase

def main():
    parser = argparse.ArgumentParser(description="Index images into ChromaDB.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the directory containing images.")
    parser.add_argument("--db_path", type=str, default="./chroma_db", help="Path to ChromaDB storage.")
    
    args = parser.parse_args()
    
    # Initialize components
    extractor = FeatureExtractor()
    db = ImageDatabase(db_path=args.db_path)
    
    print(f"Starting indexing. Current DB count: {db.get_count()}")
    
    # Valid image extensions
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    
    count_added = 0
    # Walk through the data directory recursively
    for root, _, files in os.walk(args.data_dir):
        for file in files:
            if file.lower().endswith(valid_extensions):
                file_path = os.path.join(root, file)
                try:
                    # Open image
                    img = Image.open(file_path)
                    
                    # Extract feature vector
                    feature_vector = extractor.extract_feature(img)
                    
                    # Store in database
                    # Use relative path or meaningful name as metadata
                    rel_path = os.path.relpath(file_path, start=args.data_dir)
                    db.add_image(
                        feature_vector=feature_vector,
                        image_path=file_path,
                        metadata={"filename": file, "folder": root, "relative_path": rel_path}
                    )
                    count_added += 1
                    print(f"[{count_added}] Indexed: {file.encode('utf-8', 'replace').decode('utf-8')}")
                    
                except Exception as e:
                    print(f"Error processing: {e}")
                    
    print(f"Indexing complete. Indexed {count_added} images.")
    print(f"New DB count: {db.get_count()}")

if __name__ == "__main__":
    main()

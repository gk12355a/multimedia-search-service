import chromadb
import uuid
import os

class ImageDatabase:
    def __init__(self, db_path="./chroma_db", collection_name="image_features"):
        # Initialize the ChromaDB client pointing to a local persist directory
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Create or get the collection. 
        # Using cosine similarity as default space.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
    def add_image(self, feature_vector: list, image_path: str, metadata: dict = None, doc_id: str = None):
        """
        Add a single image's feature vector to the database.
        """
        if metadata is None:
            metadata = {}
        metadata["image_path"] = image_path
        
        # We use the provided doc_id, or generate a random uuid if none is provided
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        
        self.collection.add(
            ids=[doc_id],
            embeddings=[feature_vector],
            metadatas=[metadata]
        )
        return doc_id

    def search_similar(self, query_vector: list, top_k: int = 5):
        """
        Search for top_k similar images given a query vector.
        """
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k
        )
        
        # Parse the results
        similar_images = []
        if results['distances'] and len(results['distances']) > 0:
            distances = results['distances'][0]
            metadatas = results['metadatas'][0]
            
            for dist, meta in zip(distances, metadatas):
                similar_images.append({
                    "distance": dist,
                    "image_path": meta.get("image_path", ""),
                    "metadata": meta
                })
                
        return similar_images

    def get_count(self):
        return self.collection.count()
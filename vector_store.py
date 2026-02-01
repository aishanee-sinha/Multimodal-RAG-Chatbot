"""
Vector Store Module
Manages Pinecone index creation and data upsert
"""
from pinecone import Pinecone
from config import (
    PINECONE_API_KEY, 
    TEXT_INDEX, 
    IMAGE_INDEX, 
    SPARSE_TEXT_INDEX,
    PINECONE_CLOUD,
    PINECONE_REGION,
    NAMESPACE
)


class VectorStore:
    """Manages Pinecone vector store operations"""
    
    def __init__(self):
        """Initialize Pinecone client and indexes"""
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.text_idx = None
        self.sp_text_idx = None
        self.image_idx = None
    
    def setup_indexes(self, recreate=False):
        """
        Setup Pinecone indexes for text and images.
        
        Args:
            recreate: If True, delete and recreate existing indexes
        """
        if recreate:
            self._delete_existing_indexes()
        
        self._create_text_index()
        self._create_sparse_text_index()
        self._create_image_index()
        self._initialize_index_objects()
    
    def _delete_existing_indexes(self):
        """Delete existing indexes"""
        if TEXT_INDEX in self.pc.list_indexes().names():
            self.pc.delete_index(TEXT_INDEX)
            print(f"Deleted existing index: {TEXT_INDEX}")
        
        if SPARSE_TEXT_INDEX in self.pc.list_indexes().names():
            self.pc.delete_index(SPARSE_TEXT_INDEX)
            print(f"Deleted existing index: {SPARSE_TEXT_INDEX}")
        
        if IMAGE_INDEX in self.pc.list_indexes().names():
            self.pc.delete_index(IMAGE_INDEX)
            print(f"Deleted existing index: {IMAGE_INDEX}")
    
    def _create_text_index(self):
        """Create dense text index"""
        if TEXT_INDEX not in self.pc.list_indexes().names():
            print(f"Creating Pinecone index: {TEXT_INDEX}...")
            
            if not self.pc.has_index(TEXT_INDEX):
                self.pc.create_index_for_model(
                    name=TEXT_INDEX,
                    cloud=PINECONE_CLOUD,
                    region=PINECONE_REGION,
                    embed={
                        "model": "llama-text-embed-v2",
                        "field_map": {"text": "chunk_text"}
                    }
                )
                print(f"Index {TEXT_INDEX} created.")
        else:
            print(f"Pinecone index {TEXT_INDEX} already exists.")
    
    def _create_sparse_text_index(self):
        """Create sparse text index"""
        if SPARSE_TEXT_INDEX not in self.pc.list_indexes().names():
            print(f"Creating Pinecone index: {SPARSE_TEXT_INDEX}...")
            
            if not self.pc.has_index(SPARSE_TEXT_INDEX):
                self.pc.create_index_for_model(
                    name=SPARSE_TEXT_INDEX,
                    cloud=PINECONE_CLOUD,
                    region=PINECONE_REGION,
                    embed={
                        "model": "pinecone-sparse-english-v0",
                        "field_map": {"text": "chunk_text"}
                    }
                )
                print(f"Index {SPARSE_TEXT_INDEX} created.")
        else:
            print(f"Pinecone index {SPARSE_TEXT_INDEX} already exists.")
    
    def _create_image_index(self):
        """Create image index"""
        if IMAGE_INDEX not in self.pc.list_indexes().names():
            print(f"Creating Pinecone index: {IMAGE_INDEX}...")
            
            if not self.pc.has_index(IMAGE_INDEX):
                self.pc.create_index_for_model(
                    name=IMAGE_INDEX,
                    cloud=PINECONE_CLOUD,
                    region=PINECONE_REGION,
                    embed={
                        "model": "llama-text-embed-v2",
                        "field_map": {"text": "chunk_text"}
                    }
                )
                print(f"Index {IMAGE_INDEX} created.")
        else:
            print(f"Pinecone index {IMAGE_INDEX} already exists.")
    
    def _initialize_index_objects(self):
        """Initialize Pinecone Index objects"""
        self.text_idx = self.pc.Index(TEXT_INDEX)
        self.sp_text_idx = self.pc.Index(SPARSE_TEXT_INDEX)
        self.image_idx = self.pc.Index(IMAGE_INDEX)
        print("Pinecone index objects initialized.")
    
    def upsert_text(self, vectors):
        """
        Upsert text vectors to both dense and sparse indexes.
        
        Args:
            vectors: List of vector dictionaries
        """
        self.text_idx.upsert_records(NAMESPACE, vectors)
        self.sp_text_idx.upsert_records(NAMESPACE, vectors)
        print(f"Upserted {len(vectors)} text vectors.")
    
    def upsert_images(self, vectors):
        """
        Upsert image vectors to image index.
        
        Args:
            vectors: List of vector dictionaries
        """
        self.image_idx.upsert_records(NAMESPACE, vectors)
        print(f"Upserted {len(vectors)} image vectors.")

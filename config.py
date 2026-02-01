"""
Configuration file for Multimodal RAG Chatbot
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
GOOGLE_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Index Names
TEXT_INDEX = "who-text-index"
IMAGE_INDEX = "who-image-index"
SPARSE_TEXT_INDEX = f"{TEXT_INDEX}-sparse"
NAMESPACE = "who-pdf"

# Model Names
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_MODEL = "openai/clip-vit-base-patch32"
LLM_MODEL_NAME = "gemini-2.5-flash"

# Retrieval Parameters
TOP_K_TEXT = 10
TOP_K_RERANK = 5
TOP_K_IMAGES = 3
IMAGE_THRESHOLD = 0.5

# Chunking Parameters
MAX_TOKENS = 1200
OVERLAP_TOKENS = 120

# Pinecone Configuration
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

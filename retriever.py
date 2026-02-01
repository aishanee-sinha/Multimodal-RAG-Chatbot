"""
Retrieval Module
Handles query reformulation and context retrieval
"""
from typing import List, Dict, Any
from google import genai
from pinecone import Pinecone
from config import (
    GOOGLE_API_KEY,
    LLM_MODEL_NAME,
    PINECONE_API_KEY,
    TEXT_INDEX,
    SPARSE_TEXT_INDEX,
    IMAGE_INDEX,
    NAMESPACE
)
import os


# Set API key
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY


REFORM_PROMPT = """
You are a concise search-query reformulator. Given conversation history and a user query,
produce a single-line standalone search query that preserves intent and context.

History:
{history}

User query:
{query}

Standalone query:
"""


class Retriever:
    """Handles retrieval operations"""
    
    def __init__(self):
        """Initialize retriever with Pinecone and Gemini clients"""
        self.client = genai.Client()
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.text_idx = self.pc.Index(TEXT_INDEX)
        self.sp_text_idx = self.pc.Index(SPARSE_TEXT_INDEX)
        self.image_idx = self.pc.Index(IMAGE_INDEX)
    
    def reformulate_query(self, query: str, history: List[str]) -> str:
        """
        Reformulate query based on conversation history.
        
        Args:
            query: User's original query
            history: List of previous conversation turns
        
        Returns:
            Reformulated standalone query
        """
        history_text = "\n".join(history[-6:])  # last 6 turns
        prompt = REFORM_PROMPT.format(history=history_text, query=query)
        
        response = self.client.models.generate_content(
            model=LLM_MODEL_NAME,
            contents=[prompt]
        )
        
        return response.text.strip()
    
    def retrieve_context(
        self, 
        query: str, 
        history: List[str] = None,
        top_k_dense: int = 5,
        top_k_sparse: int = 5,
        top_k_rerank: int = 3,
        top_k_images: int = 3,
        img_threshold: float = 0.5
    ):
        """
        Retrieve relevant context from text and image indexes.
        
        Args:
            query: User's query
            history: Conversation history
            top_k_dense: Number of results from dense search
            top_k_sparse: Number of results from sparse search
            top_k_rerank: Number of results after reranking
            top_k_images: Number of image results
            img_threshold: Minimum score threshold for images
        
        Returns:
            tuple: (reranked text documents, image documents)
        """
        history = history or []
        reform_q = self.reformulate_query(query, history)
        
        # Search dense index
        dense_results = self.text_idx.search(
            namespace=NAMESPACE,
            query={
                "top_k": top_k_dense,
                "inputs": {'text': reform_q}
            }
        )
        
        # Search sparse index
        sparse_results = self.sp_text_idx.search(
            namespace=NAMESPACE,
            query={
                "top_k": top_k_sparse,
                "inputs": {'text': reform_q}
            }
        )
        
        # Combine results
        dense_documents = dense_results['result']['hits']
        sp_documents = sparse_results['result']['hits']
        
        docs = []
        for doc in dense_documents:
            docs.append({
                '_id': doc['_id'], 
                'chunk_text': doc['fields']['chunk_text']
            })
        for doc in sp_documents:
            docs.append({
                '_id': doc['_id'], 
                'chunk_text': doc['fields']['chunk_text']
            })
        
        # Rerank results
        ranked_results = self.pc.inference.rerank(
            model="bge-reranker-v2-m3",
            query=reform_q,
            documents=docs,
            top_n=top_k_rerank,
            rank_fields=["chunk_text"],
            return_documents=True,
            parameters={"truncate": "END"}
        )
        
        top_docs = ranked_results.data
        
        # Search image index
        image_results = self.image_idx.search(
            namespace=NAMESPACE,
            query={
                "top_k": top_k_images,
                "inputs": {'text': reform_q}
            }
        )
        
        image_documents = image_results['result']['hits']
        
        return top_docs, image_documents


def serialize_top_docs(docs: List[Any], max_chars: int = 5000) -> str:
    """
    Serialize top documents for LLM input.
    
    Args:
        docs: List of document objects with scores
        max_chars: Maximum characters per document
    
    Returns:
        Formatted string of documents
    """
    pieces = []
    for i, doc in enumerate(docs, start=1):
        mid = doc.document.get("_id")
        snip = doc.document.get("chunk_text").replace("\n", " ")
        pieces.append(f"score={doc.score:.4f}| text={snip}")
    
    return "\n\n".join(pieces)

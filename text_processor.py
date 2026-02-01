"""
Text Processing Module
Handles text extraction and chunking from PDFs
"""
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
import re
import tiktoken


def extract_paragraph_docs(pdf_path, max_tokens=1200, overlap_tokens=120):
    """
    Extract paragraphs from a PDF and return a list of document dictionaries.
    
    Args:
        pdf_path: Path to the PDF file
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Overlap tokens between chunks
    
    Returns:
        List of document dictionaries with page_content and metadata
    """
    enc = tiktoken.get_encoding("cl100k_base")
    
    def normalize_ws(s: str) -> str:
        """Normalize whitespace in string"""
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r" *\n+", "\n", s)
        return s.strip()
    
    def merge_lines_to_paragraphs(lines):
        """Merge lines into paragraphs, handling hyphenation"""
        paras, buf = [], []
        for ln in lines:
            t = ln.rstrip()
            if not t:
                if buf:
                    paras.append(" ".join(buf).strip())
                    buf = []
                continue
            if t.endswith("-"):
                buf.append(t[:-1])  # de-hyphenate
            else:
                buf.append(t)
        if buf:
            paras.append(" ".join(buf).strip())
        return [p for p in paras if p]
    
    docs = []
    
    for page_no, layout in enumerate(extract_pages(pdf_path), 1):
        lines = []
        for element in layout:
            if isinstance(element, LTTextContainer):
                lines.extend(element.get_text().splitlines())
        lines.append("")  # ensure paragraph break at page end
        
        paras = merge_lines_to_paragraphs([normalize_ws(x) for x in lines])
        
        # Token-aware sub-chunking
        for para_idx, para in enumerate(paras, 1):
            ids = enc.encode(para)
            
            if len(ids) <= max_tokens:
                docs.append({
                    "page_content": para,
                    "metadata": {"page": page_no, "para": para_idx}
                })
            else:
                # Split long paragraphs
                start = 0
                sub_idx = 0
                while start < len(ids):
                    end = min(start + max_tokens, len(ids))
                    sub_text = enc.decode(ids[start:end])
                    docs.append({
                        "page_content": sub_text,
                        "metadata": {
                            "page": page_no,
                            "para": para_idx,
                            "sub": sub_idx
                        }
                    })
                    sub_idx += 1
                    if end == len(ids):
                        break
                    start = max(end - overlap_tokens, end)
    
    return docs


def build_text_vectors(docs):
    """
    Build vector representations for text documents.
    
    Args:
        docs: List of document dictionaries
    
    Returns:
        List of vector dictionaries for indexing
    """
    vectors = []
    for i, doc in enumerate(docs):
        metadata = doc['metadata'].copy()
        vectors.append({
            "id": f"text-{i}",
            "chunk_text": doc['page_content'],
        })
    return vectors


def build_image_caption_vectors(images):
    """
    Build vector representations for image captions.
    
    Args:
        images: List of image dictionaries with metadata
    
    Returns:
        List of vector dictionaries for indexing
    """
    vectors = []
    for i, img in enumerate(images):
        vectors.append({
            "_id": f"{img['figure_number']}",
            "chunk_text": img['context'],
            "filename": img['filename'],
            "caption": img["context"]
        })
    return vectors

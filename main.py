"""
Main Pipeline Script
Orchestrates the entire RAG chatbot workflow
"""
import argparse
from pdf_extractor import extract_figures_from_pdf
from text_processor import extract_paragraph_docs, build_text_vectors, build_image_caption_vectors
from image_loader import load_images_from_directory
from vector_store import VectorStore
from retriever import Retriever, serialize_top_docs
from answer_generator import AnswerGenerator
from config import MAX_TOKENS, OVERLAP_TOKENS


def extract_data(pdf_path: str, output_folder: str = "figures_method1"):
    """
    Extract figures and text from PDF.
    
    Args:
        pdf_path: Path to PDF file
        output_folder: Folder to save extracted figures
    
    Returns:
        tuple: (text documents, images)
    """
    print("=" * 50)
    print("STEP 1: Extracting figures from PDF")
    print("=" * 50)
    
    figures, metadata = extract_figures_from_pdf(pdf_path, output_folder)
    
    print("\n" + "=" * 50)
    print("STEP 2: Extracting text from PDF")
    print("=" * 50)
    
    docs = extract_paragraph_docs(pdf_path, MAX_TOKENS, OVERLAP_TOKENS)
    print(f"Extracted {len(docs)} text chunks")
    
    print("\n" + "=" * 50)
    print("STEP 3: Loading images and metadata")
    print("=" * 50)
    
    images = load_images_from_directory(output_folder)
    
    return docs, images


def index_data(docs, images):
    """
    Index text and images into Pinecone.
    
    Args:
        docs: List of text documents
        images: List of image dictionaries
    """
    print("\n" + "=" * 50)
    print("STEP 4: Building vectors")
    print("=" * 50)
    
    text_vectors = build_text_vectors(docs)
    image_caption_vectors = build_image_caption_vectors(images)
    
    print(f"Built {len(text_vectors)} text vectors")
    print(f"Built {len(image_caption_vectors)} image caption vectors")
    
    print("\n" + "=" * 50)
    print("STEP 5: Setting up Pinecone indexes")
    print("=" * 50)
    
    vector_store = VectorStore()
    vector_store.setup_indexes(recreate=False)
    
    print("\n" + "=" * 50)
    print("STEP 6: Upserting data to Pinecone")
    print("=" * 50)
    
    vector_store.upsert_text(text_vectors)
    vector_store.upsert_images(image_caption_vectors)
    
    print("\nData indexing complete!")


def run_chatbot():
    """Run interactive chatbot"""
    print("\n" + "=" * 50)
    print("RAG CHATBOT - Interactive Mode")
    print("=" * 50)
    print("Type 'exit' or 'quit' to end the conversation\n")
    
    retriever = Retriever()
    generator = AnswerGenerator()
    
    conversation_history = []
    
    while True:
        # Get user input
        question = input("\nYou: ").strip()
        
        if question.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        # Retrieve context
        print("Retrieving context...")
        top_docs, images = retriever.retrieve_context(
            question, 
            history=conversation_history
        )
        
        # Serialize documents
        serialized_text = serialize_top_docs(top_docs)
        
        # Generate answer
        print("Generating answer...")
        answer, fig_ref = generator.generate_answer(
            question, 
            serialized_text, 
            images
        )
        
        # Display answer
        print(f"\nAssistant: {answer}")
        if fig_ref:
            print(f"Reference: Figure {fig_ref}")
        
        # Update conversation history
        conversation_history.append(question)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Multimodal RAG Chatbot Pipeline"
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['extract', 'index', 'chat', 'full'],
        default='chat',
        help='Mode to run: extract, index, chat, or full pipeline'
    )
    parser.add_argument(
        '--pdf',
        type=str,
        default='WHO_document.pdf',
        help='Path to PDF file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='figures_method1',
        help='Output folder for extracted figures'
    )
    
    args = parser.parse_args()
    
    if args.mode in ['extract', 'full']:
        docs, images = extract_data(args.pdf, args.output)
    
    if args.mode in ['index', 'full']:
        if args.mode == 'index':
            # Load data if not already extracted
            docs = extract_paragraph_docs(args.pdf, MAX_TOKENS, OVERLAP_TOKENS)
            images = load_images_from_directory(args.output)
        index_data(docs, images)
    
    if args.mode in ['chat', 'full']:
        run_chatbot()


if __name__ == "__main__":
    main()

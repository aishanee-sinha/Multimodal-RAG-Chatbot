# Multimodal RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that can answer questions based on PDF documents containing both text and figures. The system extracts figures, processes text, indexes everything in Pinecone vector database, and uses Google's Gemini model to generate contextual answers.

## Features

- **PDF Figure Extraction**: Automatically detects and extracts figures with captions from PDFs
- **Text Processing**: Intelligent text chunking with token-aware splitting
- **Multimodal Retrieval**: Searches both text and image captions
- **Hybrid Search**: Combines dense and sparse retrieval with reranking
- **Conversation Context**: Maintains conversation history for follow-up questions
- **Batch Processing**: Process multiple questions from CSV files
- **Interactive Chat**: Real-time conversational interface

## Architecture

```
┌─────────────────┐
│   PDF Document  │
└────────┬────────┘
         │
         ├──────────────────┬─────────────────┐
         │                  │                 │
    ┌────▼────┐      ┌─────▼──────┐   ┌─────▼──────┐
    │ Figures │      │    Text    │   │  Metadata  │
    └────┬────┘      └─────┬──────┘   └─────┬──────┘
         │                 │                 │
         └────────┬────────┴─────────────────┘
                  │
          ┌───────▼────────┐
          │  Vector Store  │
          │   (Pinecone)   │
          └───────┬────────┘
                  │
          ┌───────▼────────┐
          │   Retrieval    │
          │ Dense + Sparse │
          │   + Rerank     │
          └───────┬────────┘
                  │
          ┌───────▼────────┐
          │ Answer Gen     │
          │ (Gemini 2.5)   │
          └────────────────┘
```

## Project Structure

```
.
├── config.py               # Configuration and environment variables
├── pdf_extractor.py        # PDF figure extraction logic
├── text_processor.py       # Text extraction and chunking
├── image_loader.py         # Image loading utilities
├── vector_store.py         # Pinecone index management
├── retriever.py           # Query reformulation and retrieval
├── answer_generator.py    # Answer generation with Gemini
├── main.py               # Main pipeline orchestrator
├── batch_processor.py    # Batch question processing
├── requirements.txt      # Python dependencies
├── .env.example         # Example environment variables
└── README.md           # This file
```

## Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd multimodal-rag-chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```
PINECONE_API_KEY=your_pinecone_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

**Getting API Keys:**

- **Pinecone**: Sign up at [pinecone.io](https://www.pinecone.io/) and create an API key
- **Google Gemini**: Get an API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

## Usage

### Full Pipeline (Extract, Index, Chat)

Run the entire pipeline from start to finish:

```bash
python main.py --mode full --pdf your_document.pdf
```

### Step-by-Step Usage

#### 1. Extract Figures and Text

```bash
python main.py --mode extract --pdf your_document.pdf --output figures_output
```

This will:
- Extract all figures from the PDF
- Save figures as PNG files
- Create a `figures_metadata.json` file
- Extract and chunk text content

#### 2. Index Data into Pinecone

```bash
python main.py --mode index --pdf your_document.pdf
```

This will:
- Create Pinecone indexes (dense, sparse, and image)
- Build vector representations
- Upload data to Pinecone

#### 3. Run Interactive Chatbot

```bash
python main.py --mode chat
```

Example interaction:

```
You: What were the top causes of death globally in 2021?
Retrieving context...
Generating answer...
Assistant: In 2021, the top causes of death globally included ischaemic heart disease, COVID-19, and stroke.
Reference: Figure 1.7

You: exit
Goodbye!
```

### Batch Processing

Process multiple questions from a CSV file:

```bash
python batch_processor.py --input questions.csv --output answers.csv --rate-limit 20
```

**Input CSV Format:**

```csv
id,conversation_id,question_id,question
1,1,1,"What happened to global life expectancy during COVID-19?"
2,1,2,"Which regions were hit hardest?"
3,2,1,"What were the top causes of death in 2021?"
```

**Output CSV Format:**

```csv
id,conversation_id,question_id,answer,figure_references
1,1,1,"Global life expectancy declined by 1.8 years...",Figure 1.3
2,1,2,"The Americas and South-East Asia regions...",0
3,2,1,"Ischaemic heart disease, COVID-19, and stroke",Figure 1.7
```

## Configuration

### Environment Variables (`.env`)

- `PINECONE_API_KEY`: Your Pinecone API key
- `GEMINI_API_KEY`: Your Google Gemini API key

### config.py Parameters

```python
# Index Names
TEXT_INDEX = "who-text-index"           # Dense text index
IMAGE_INDEX = "who-image-index"         # Image caption index
SPARSE_TEXT_INDEX = "who-text-index-sparse"  # Sparse text index
NAMESPACE = "who-pdf"                   # Pinecone namespace

# Models
LLM_MODEL_NAME = "gemini-2.5-flash"    # Gemini model
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_MODEL = "openai/clip-vit-base-patch32"

# Retrieval Parameters
TOP_K_TEXT = 10                         # Initial text results
TOP_K_RERANK = 5                        # After reranking
TOP_K_IMAGES = 3                        # Image results
IMAGE_THRESHOLD = 0.5                   # Min score for images

# Chunking Parameters
MAX_TOKENS = 1200                       # Max tokens per chunk
OVERLAP_TOKENS = 120                    # Overlap between chunks
```

## Module Documentation

### pdf_extractor.py

Extracts figures from PDF documents by detecting figure captions and cropping regions.

**Key Functions:**
- `extract_figures_from_pdf(pdf_path, output_folder)`: Main extraction function
- `save_metadata(metadata, output_folder)`: Saves figure metadata
- `load_metadata(metadata_path)`: Loads saved metadata
- `search_figures(metadata, search_term)`: Searches figures by caption

### text_processor.py

Handles text extraction and intelligent chunking from PDFs.

**Key Functions:**
- `extract_paragraph_docs(pdf_path, max_tokens, overlap_tokens)`: Extracts and chunks text
- `build_text_vectors(docs)`: Builds vectors for text indexing
- `build_image_caption_vectors(images)`: Builds vectors for image captions

### vector_store.py

Manages Pinecone vector database operations.

**Class: VectorStore**
- `setup_indexes(recreate=False)`: Creates/initializes Pinecone indexes
- `upsert_text(vectors)`: Uploads text vectors
- `upsert_images(vectors)`: Uploads image vectors

### retriever.py

Handles query processing and context retrieval.

**Class: Retriever**
- `reformulate_query(query, history)`: Reformulates query with conversation context
- `retrieve_context(query, history, ...)`: Retrieves relevant documents and images

**Helper Functions:**
- `serialize_top_docs(docs, max_chars)`: Formats documents for LLM

### answer_generator.py

Generates answers using Gemini model.

**Class: AnswerGenerator**
- `generate_answer(question, doc_texts, artifacts, image_dir)`: Generates contextual answer

## How It Works

### 1. Document Processing

The system processes PDFs in three stages:

1. **Figure Extraction**
   - Scans PDF for figure captions (e.g., "Figure 1.1")
   - Crops regions containing figures
   - Extracts caption text
   - Saves as PNG files with metadata

2. **Text Extraction**
   - Extracts text using pdfminer
   - Merges lines into paragraphs
   - Handles hyphenation
   - Chunks based on token limits with overlap

3. **Vectorization**
   - Converts text to embeddings using LLaMA
   - Creates both dense and sparse representations
   - Stores image captions as text embeddings

### 2. Retrieval Process

When a user asks a question:

1. **Query Reformulation**
   - Analyzes conversation history
   - Reformulates query as standalone question
   - Preserves context and intent

2. **Hybrid Search**
   - Searches dense index (semantic similarity)
   - Searches sparse index (keyword matching)
   - Combines results

3. **Reranking**
   - Uses BGE reranker to score relevance
   - Returns top-k most relevant chunks

4. **Image Retrieval**
   - Searches image captions
   - Returns relevant figures

### 3. Answer Generation

1. **Context Assembly**
   - Serializes retrieved documents
   - Loads relevant images
   - Formats for LLM

2. **Generation**
   - Sends to Gemini 2.5
   - Includes system prompt for factual grounding
   - References figures when appropriate

3. **Response**
   - Returns answer with figure references
   - Maintains conversation context

## Advanced Usage

### Custom Configuration

You can customize retrieval parameters:

```python
from retriever import Retriever

retriever = Retriever()
docs, images = retriever.retrieve_context(
    query="Your question",
    history=["Previous", "questions"],
    top_k_dense=10,      # More initial results
    top_k_sparse=10,
    top_k_rerank=5,      # More refined results
    top_k_images=5,      # More images
    img_threshold=0.3    # Lower threshold
)
```

### Using Individual Modules

```python
# Extract figures only
from pdf_extractor import extract_figures_from_pdf

figures, metadata = extract_figures_from_pdf("document.pdf", "output_dir")

# Process text only
from text_processor import extract_paragraph_docs

docs = extract_paragraph_docs("document.pdf", max_tokens=1000)

# Load and search images
from image_loader import load_images_from_directory

images = load_images_from_directory("figures_method1")
```

## Troubleshooting

### Common Issues

#### 1. API Key Errors

```
Error: Pinecone API key not found
```

**Solution**: Make sure `.env` file exists and contains valid API keys:

```bash
cp .env.example .env
# Edit .env and add your keys
```

#### 2. Index Already Exists

```
Error: Index already exists
```

**Solution**: Delete existing indexes or set `recreate=True`:

```python
vector_store = VectorStore()
vector_store.setup_indexes(recreate=True)
```

#### 3. Rate Limiting

```
Error: Rate limit exceeded
```

**Solution**: Increase wait time in batch processing:

```bash
python batch_processor.py --rate-limit 30  # Increase from 20 to 30 seconds
```

#### 4. PDF Extraction Issues

```
Warning: No figures extracted
```

**Solution**: 
- Check if PDF contains figure captions starting with "Figure"
- Try manual verification of PDF structure
- Ensure PDF is text-based (not scanned images)

### Debug Mode

Enable detailed logging:

```python
import logging

logging.basicConfig(level=logging.DEBUG)
```

## Performance Optimization

### For Large Documents

1. **Increase chunk size** for fewer but larger chunks:
   ```python
   # In config.py
   MAX_TOKENS = 2000
   OVERLAP_TOKENS = 200
   ```

2. **Batch upsert** for faster indexing:
   ```python
   # Process in batches of 100
   for i in range(0, len(vectors), 100):
       batch = vectors[i:i+100]
       vector_store.upsert_text(batch)
   ```

3. **Use fewer retrieval results**:
   ```python
   # In config.py
   TOP_K_TEXT = 5
   TOP_K_RERANK = 3
   ```

## Examples

### Example 1: Medical Document Q&A

```python
from main import extract_data, index_data

# Process medical document
docs, images = extract_data("medical_report.pdf", "medical_figures")
index_data(docs, images)

# Ask questions
from retriever import Retriever, serialize_top_docs
from answer_generator import AnswerGenerator

retriever = Retriever()
generator = AnswerGenerator()

question = "What are the side effects of the treatment?"
docs, imgs = retriever.retrieve_context(question)
text = serialize_top_docs(docs)
answer, fig_ref = generator.generate_answer(question, text, imgs)

print(f"Answer: {answer}")
```

### Example 2: Research Paper Analysis

```python
# Process multiple papers
papers = ["paper1.pdf", "paper2.pdf", "paper3.pdf"]

for paper in papers:
    docs, images = extract_data(paper, f"figures_{paper}")
    index_data(docs, images)

# Run comparative analysis
questions = [
    "What methodologies were used?",
    "What were the main findings?",
    "How do the results compare?"
]

for q in questions:
    docs, imgs = retriever.retrieve_context(q)
    # ... generate answer
```

## API Reference

### Main Pipeline

```python
# Extract, index, and chat
python main.py --mode full --pdf document.pdf

# Options:
#   --mode: extract, index, chat, full
#   --pdf: Path to PDF file
#   --output: Output folder for figures
```

### Batch Processing

```python
# Process CSV questions
python batch_processor.py --input questions.csv --output answers.csv

# Options:
#   --input: Input CSV path
#   --output: Output CSV path
#   --rate-limit: Seconds between requests
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **PyMuPDF** for PDF processing
- **Pinecone** for vector database
- **Google Gemini** for answer generation
- **LangChain** for RAG framework components




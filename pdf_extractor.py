"""
PDF Figure Extraction Module
Extracts figures and metadata from PDF documents
"""
import fitz  # PyMuPDF
import re
import json
from pathlib import Path
from datetime import datetime


def extract_figures_from_pdf(pdf_path, output_folder="extracted_figures"):
    """
    Extract figures from PDF by detecting figure captions and cropping regions.
    
    Args:
        pdf_path: Path to the PDF file
        output_folder: Folder to save extracted figures
    
    Returns:
        tuple: (list of figure filepaths, list of metadata dictionaries)
    """
    # Create output folder
    Path(output_folder).mkdir(exist_ok=True)
    
    # Open PDF
    doc = fitz.open(pdf_path)
    figures_extracted = []
    metadata = []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # Get all text blocks with formatting info
        blocks = page.get_text("dict")["blocks"]
        figure_regions = []
        
        for block in blocks:
            if "lines" not in block:
                continue
            
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    text = text.split('\n')
                    if len(text) > 1 and text[0] == "":
                        text = text[1]
                    else:
                        text = text[0]
                    
                    # Check if this looks like a figure caption
                    # Pattern: "Figure X.X" or "Figure X"
                    if re.match(r'^Figure\s+\d+\.?\d*', text, re.IGNORECASE):
                        # Get the bounding box of this text
                        bbox = span["bbox"]
                        
                        # Store figure info
                        figure_regions.append({
                            "caption": text,
                            "y_position": bbox[1],  # Top y-coordinate
                            "bbox": bbox,
                            "page": page_num
                        })
        
        # Process detected figures
        for i, fig_info in enumerate(figure_regions):
            # Determine the crop region
            y_start = fig_info["y_position"]
            
            # End at next figure or page bottom
            if i + 1 < len(figure_regions):
                y_end = figure_regions[i + 1]["y_position"]
            else:
                y_end = page.rect.height
            
            # Add margins
            margin_top = 20
            margin_bottom = 20
            margin_sides = 40
            
            # Create crop rectangle
            crop_rect = fitz.Rect(
                margin_sides,
                max(0, y_start - margin_top),
                page.rect.width - margin_sides,
                min(page.rect.height, y_end + margin_bottom)
            )
            
            # Extract the figure region with 2x scale for better quality
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat, clip=crop_rect)
            
            # Extract figure number from caption
            figure_number_match = re.search(
                r'Figure\s+(\d+\.?\d*)', 
                fig_info["caption"], 
                re.IGNORECASE
            )
            figure_number = figure_number_match.group(1) if figure_number_match else "unknown"
            
            # Get full caption text
            caption_rect = fitz.Rect(
                fig_info["bbox"][0], 
                fig_info["bbox"][1],
                page.rect.width - margin_sides, 
                fig_info["bbox"][3] + 50
            )
            full_caption = page.get_textbox(caption_rect).strip()
            
            # Generate filename
            caption_clean = re.sub(r'[^\w\s-]', '', fig_info["caption"])
            caption_clean = re.sub(r'\s+', '_', caption_clean)
            filename = f"page_{page_num + 1}_{caption_clean}.png"
            filepath = f"{output_folder}/{filename}"
            
            # Save image
            pix.save(filepath)
            figures_extracted.append(filepath)
            
            # Clean caption
            cleaned = re.sub(r'^Figure\s+\d+\.\d+\s*\n?', '', full_caption)
            full_caption = cleaned.split('\n')[0]
            
            # Create metadata entry
            metadata_entry = {
                "figure_number": figure_number,
                "caption": full_caption,
                "filename": filename,
                "filepath": filepath,
                "page_number": page_num + 1,
                "extraction_date": datetime.now().isoformat()
            }
            metadata.append(metadata_entry)
            
            print(f"Extracted: Figure {figure_number} -> {filename}")
    
    doc.close()
    
    # Save metadata
    save_metadata(metadata, output_folder)
    
    print(f"\nTotal figures extracted: {len(figures_extracted)}")
    print(f"Metadata saved in: {output_folder}/")
    
    return figures_extracted, metadata


def save_metadata(metadata, output_folder):
    """
    Save metadata in JSON format.
    
    Args:
        metadata: List of metadata dictionaries
        output_folder: Folder to save metadata files
    """
    if not metadata:
        print("No metadata to save.")
        return
    
    # Save as JSON
    json_path = f"{output_folder}/figures_metadata.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"JSON metadata saved: {json_path}")


def load_metadata(metadata_path):
    """
    Load metadata from JSON file.
    
    Args:
        metadata_path: Path to JSON metadata file
    
    Returns:
        List of metadata dictionaries
    """
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def search_figures(metadata, search_term):
    """
    Search figures by caption or figure number.
    
    Args:
        metadata: List of metadata dictionaries
        search_term: Term to search for
    
    Returns:
        List of matching metadata entries
    """
    results = []
    search_lower = search_term.lower()
    
    for entry in metadata:
        if (search_lower in entry['caption'].lower() or
                search_lower in entry['figure_number'].lower()):
            results.append(entry)
    
    return results

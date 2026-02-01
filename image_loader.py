"""
Image Loader Module
Loads images and their metadata
"""
import os
import json


def load_images_from_directory(image_dir="./figures_method1"):
    """
    Load images and their metadata from a directory.
    
    Args:
        image_dir: Directory containing extracted images
    
    Returns:
        List of image dictionaries with metadata
    """
    image_files = []
    image_metadata = {}
    
    # Load metadata JSON
    metadata_path = os.path.join(image_dir, "figures_metadata.json")
    if not os.path.exists(metadata_path):
        print(f"Warning: No metadata file found at {metadata_path}")
        return image_files
    
    with open(metadata_path, "r") as fp:
        json_data = json.load(fp)
        for entry in json_data:
            image_metadata[entry['filename']] = entry
    
    # Process image files
    for filename in os.listdir(image_dir):
        if filename.endswith(".png"):
            filepath = os.path.join(image_dir, filename)
            
            with open(filepath, "rb") as f:
                image_bytes = f.read()
            
            # Get metadata for this image
            try:
                im_info = image_metadata[filename]
                page_num = im_info["page_number"]
                caption = im_info["caption"]
                figure_number = im_info["figure_number"]
            except KeyError:
                print(f"Warning: No metadata found for {filename}")
                continue
            
            image_files.append({
                "page": page_num,
                "bytes": image_bytes,
                "ext": "png",
                "context": f"Figure {figure_number}: {caption}",
                "figure_number": figure_number,
                "filename": filename
            })
    
    print(f"Loaded {len(image_files)} images from {image_dir} folder.")
    return image_files

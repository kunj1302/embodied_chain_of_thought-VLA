"""
Extract images from numpy files in the reasonings dataset
Converts numpy arrays to images for use in batch inference
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image

def load_npy_as_image(npy_path):
    """Load numpy file and convert to PIL Image"""
    try:
        data = np.load(npy_path)
        # Handle different array shapes
        if len(data.shape) == 3:
            # HWC format
            img_array = data
        elif len(data.shape) == 4:
            # NHWC format - take first frame
            img_array = data[0]
        else:
            print(f"Unexpected shape: {data.shape} for {npy_path}")
            return None
            
        # Ensure uint8
        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8)
        
        return Image.fromarray(img_array)
    except Exception as e:
        print(f"Error loading {npy_path}: {e}")
        return None

def extract_and_save_images(dataset_path, num_images=5, output_dir="extracted_images"):
    """Extract sample images from the reasonings dataset"""
    
    # Load dataset
    with open(dataset_path) as f:
        data = json.load(f)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Extracting up to {num_images} images from dataset...")
    
    extracted = []
    count = 0
    
    for i, (file_path, timesteps) in enumerate(data.items()):
        if count >= num_images:
            break
        
        # Try to access the numpy file
        npy_path = Path(file_path)
        
        # Skip if file doesn't exist locally
        if not npy_path.exists():
            # Try to extract task info for the example
            path_parts = file_path.split('/')
            if len(path_parts) >= 3:
                task = path_parts[-3].replace('_', ' ')
            else:
                task = "manipulate objects"
            
            print(f"[{i+1}/{num_images}] Skipping (not local): {task}")
            extracted.append({
                "instruction": task,
                "image": "test_obs.png"  # Fallback to test image
            })
            count += 1
            continue
        
        # Load image from numpy
        img = load_npy_as_image(npy_path)
        if img is None:
            continue
        
        # Save image
        output_filename = f"example_{count:03d}.jpg"
        output_file = output_path / output_filename
        img.save(output_file)
        
        # Extract instruction
        task = file_path.split('/')[-3].replace('_', ' ') if len(file_path.split('/')) >= 3 else "manipulate objects"
        
        extracted.append({
            "instruction": task,
            "image": str(output_file)
        })
        
        count += 1
        print(f"[{count}/{num_images}] Extracted: {task} -> {output_filename}")
    
    # Save config for batch_inference.py
    config_file = "inference_examples_from_dataset.json"
    with open(config_file, 'w') as f:
        json.dump(extracted, f, indent=2)
    
    print(f"\n✓ Extracted {count} images")
    print(f"✓ Saved config to: {config_file}")
    print(f"✓ Images saved in: {output_dir}/")
    print(f"\nNow run: python batch_inference.py")

if __name__ == "__main__":
    dataset_path = Path.home() / ".cache" / "reasonings_dataset.json"
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found at {dataset_path}")
        print("   Download it first: see README.md")
        exit(1)
    
    extract_and_save_images(dataset_path, num_images=10)


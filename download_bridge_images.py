"""
Download and extract images from the Bridge dataset on HuggingFace
"""
import os
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import numpy as np

def download_bridge_images(num_images=10, output_dir="bridge_images"):
    """
    Download images from the Bridge dataset on HuggingFace
    
    Args:
        num_images: Number of images to download
        output_dir: Directory to save images
    """
    print(f"📥 Downloading {num_images} images from Bridge dataset...")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    try:
        # Load the Bridge dataset from HuggingFace
        print("Loading dataset from HuggingFace...")
        ds = load_dataset("jxu124/OpenX-Embodiment", "bridge", streaming=True, split='train')
        
        examples = []
        count = 0
        
        for i, example in enumerate(ds):
            if count >= num_images:
                break
            
            try:
                # Extract the image
                # The dataset structure may vary, try different possible keys
                image_data = None
                if 'image' in example:
                    if isinstance(example['image'], bytes):
                        image_data = Image.open(io.BytesIO(example['image']))
                    elif hasattr(example['image'], 'convert'):
                        image_data = example['image'].convert('RGB')
                elif 'rgb' in example:
                    if hasattr(example['rgb'], 'convert'):
                        image_data = example['rgb'].convert('RGB')
                
                if image_data is None:
                    print(f"⚠️  Skipping example {i}: No image data found")
                    continue
                
                # Save image
                filename = f"bridge_image_{count:03d}.png"
                filepath = output_path / filename
                image_data.save(filepath)
                
                # Extract instruction/language
                instruction = example.get('language_instruction', 'manipulate objects')
                if not instruction:
                    instruction = f"bridge task {count}"
                
                examples.append({
                    "instruction": instruction,
                    "image": str(filepath)
                })
                
                count += 1
                print(f"✓ [{count}/{num_images}] Downloaded: {instruction[:50]}")
                
            except Exception as e:
                print(f"⚠️  Error processing example {i}: {e}")
                continue
        
        # Save the examples JSON
        import json
        examples_file = "bridge_examples.json"
        with open(examples_file, 'w') as f:
            json.dump(examples, f, indent=2)
        
        print(f"\n✓ Successfully downloaded {count} images")
        print(f"✓ Images saved to: {output_dir}/")
        print(f"✓ Examples file saved to: {examples_file}")
        print(f"\nTo use these images, update batch_inference.py to load from bridge_examples.json")
        
        return examples
        
    except ImportError:
        print("❌ Error: 'datasets' library not installed")
        print("Install it with: pip install datasets")
        return None
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        return None

if __name__ == "__main__":
    import io
    download_bridge_images(num_images=10, output_dir="bridge_images")


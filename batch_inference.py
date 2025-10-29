"""
Batch Inference Script for ECoT Model
Runs inference on multiple examples and tracks inference time
"""
import torch
import time
import json
import re
from pathlib import Path
from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import textwrap
import requests
from io import BytesIO
import os

# Configuration
device = "cuda:0"
model_path = "Embodied-CoT/ecot-openvla-7b-bridge"
output_file = "inference_results.jsonl"

# Load processor
print("Loading processor...")
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# Load model with 4-bit quantization (required for ~8GB GPUs)
print("Loading model with 4-bit quantization...")
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

vla = AutoModelForVision2Seq.from_pretrained(
    model_path,
    trust_remote_code=True,
    quantization_config=quantization_config,
    device_map={"": 0},
)
print("✓ Model loaded with 4-bit quantization!")

# Prompt builder
SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)

def get_openvla_prompt(instruction: str) -> str:
    return f"{SYSTEM_PROMPT} USER: What action should the robot take to {instruction.lower()}? ASSISTANT: TASK:"

def split_reasoning(text):
    """Parse reasoning text into structured components"""
    tags = [
        "TASK:", "PLAN:", "VISIBLE OBJECTS:", "SUBTASK REASONING:", 
        "SUBTASK:", "MOVE REASONING:", "MOVE:", "GRIPPER POSITION:", "ACTION:"
    ]
    
    parts = {None: text}
    for tag in tags:
        new_parts = {}
        for k, v in parts.items():
            if tag in v:
                split_text = v.split(tag, 1)
                new_parts[k] = split_text[0]
                if len(split_text) > 1:
                    new_parts[tag] = split_text[1].split("VISIBLE OBJECTS:", 1)[0] if tag != "VISIBLE OBJECTS:" else split_text[1]
            else:
                new_parts[k] = v
        parts = new_parts
    
    return parts

def visualize_reasoning(image, generated_text, instruction, output_path):
    """Create a visualization of the image with reasoning overlay"""
    
    # Parse reasoning
    reasoning = split_reasoning(generated_text)
    
    # Extract key text sections
    text_parts = []
    for tag in ['TASK:', 'PLAN:', 'SUBTASK REASONING:', 'SUBTASK:', 'MOVE REASONING:', 'MOVE:', 'VISIBLE OBJECTS:', 'GRIPPER POSITION:']:
        if tag in reasoning:
            text_parts.append(f"{tag}\n{reasoning[tag].strip()}")
    
    caption = "\n\n".join(text_parts)
    
    # Create text overlay image
    base = Image.fromarray(np.ones((480, 640, 3), dtype=np.uint8) * 255)
    draw = ImageDraw.Draw(base)
    
    # Try to use system font
    try:
        font_path = os.path.join(cv2.__path__[0], 'qt', 'fonts', 'DejaVuSans.ttf')
        font = ImageFont.truetype(font_path, size=12)
    except:
        font = ImageFont.load_default()
    
    # Word wrap and draw text
    color = (0, 0, 0)
    y_offset = 20
    for line in caption.split('\n'):
        wrapper = textwrap.TextWrapper(width=70, replace_whitespace=False)
        word_list = wrapper.wrap(text=line)
        for text in word_list:
            draw.text((20, y_offset), text, fill=color, font=font)
            y_offset += 16
    
    # Convert image to numpy array
    img_arr = np.array(image)
    
    # Concatenate images side by side
    reasoning_img = Image.fromarray(np.concatenate([img_arr, np.array(base)], axis=1))
    
    # Save the visualization
    reasoning_img.save(output_path)
    
    return output_path

# Load image from URL or path
def load_image(source):
    if source.startswith("http"):
        response = requests.get(source)
        return Image.open(BytesIO(response.content)).convert("RGB")
    else:
        # Try to find image in extracted_images/ directory
        if not Path(source).exists() and Path("extracted_images").exists():
            extracted_path = Path("extracted_images") / source
            if extracted_path.exists():
                source = str(extracted_path)
        return Image.open(source).convert("RGB")

# Load examples from extracted dataset if it exists
def load_examples_from_file(file_path):
    """Load examples from a JSON file"""
    with open(file_path) as f:
        return json.load(f)

# Define test examples (you can modify this)
test_examples = [
    {
        "instruction": "place the watermelon on the towel",
        "image": "https://raw.githubusercontent.com/MichalZawalski/embodied-CoT/main/test_obs.png"
    },
    {
        "instruction": "drop the watermelon on right of the towel",
        "image": "https://raw.githubusercontent.com/MichalZawalski/embodied-CoT/main/test_obs.png"
    },
]

# Skip loading from JSON files - using only hardcoded test examples above
# Load Bridge examples (preferred - contains real Bridge dataset instructions)
# bridge_file = Path("bridge_examples.json")
# if bridge_file.exists():
#     print(f"\n📁 Loading Bridge dataset examples from {bridge_file}")
#     bridge_examples = load_examples_from_file(bridge_file)
#     test_examples.extend(bridge_examples)
#     print(f"✓ Loaded {len(bridge_examples)} Bridge task instructions")
# else:
#     # Fallback to extracted examples
#     extracted_file = Path("inference_examples_from_dataset.json")
#     if extracted_file.exists():
#         print(f"\n📁 Loading extracted examples from {extracted_file}")
#         extracted_examples = load_examples_from_file(extracted_file)
#         
#         # Add examples that use test_obs.png
#         test_obs_examples = [ex for ex in extracted_examples if ex["image"] == "test_obs.png" and ex["instruction"] != ""][:5]
#         test_examples.extend(test_obs_examples)

def run_inference(instruction, image_path_or_url, output_dir="inference_outputs"):
    """Run inference on a single example and return results"""
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Load image
    image = load_image(image_path_or_url)
    
    # Create prompt
    prompt = get_openvla_prompt(instruction)
    
    # Process inputs
    inputs = processor(prompt, image)
    
    # Figure out the vision tower dtype
    vision_dtype = next(vla.vision_backbone.parameters()).dtype
    
    # Move inputs to device
    for k, v in inputs.items():
        if k == "pixel_values":
            inputs[k] = v.to(device=device, dtype=vision_dtype)
        else:
            inputs[k] = v.to(device)
    
    # Run inference with timing
    torch.manual_seed(0)
    start_time = time.time()
    
    action, generated_ids = vla.predict_action(
        **inputs, 
        unnorm_key="bridge_orig", 
        do_sample=False, 
        max_new_tokens=1024
    )
    
    inference_time = time.time() - start_time
    generated_text = processor.batch_decode(generated_ids)[0]
    
    # Create a safe filename from instruction
    safe_name = re.sub(r'[^\w\-_\.]', '_', instruction[:50])
    output_path = Path(output_dir) / f"{safe_name}_reasoning.png"
    
    # Visualize and save
    visualize_reasoning(image, generated_text, instruction, str(output_path))
    
    return {
        "instruction": instruction,
        "action": action.tolist(),
        "generated_text": generated_text,
        "inference_time_seconds": inference_time,
        "visualization_path": str(output_path),
        "image_path": image_path_or_url,
        "timestamp": time.time()
    }

# Run batch inference
print("\n" + "=" * 80)
print(f"Running inference on {len(test_examples)} examples")
print("=" * 80)

results = []

for i, example in enumerate(test_examples):
    print(f"\n[{i+1}/{len(test_examples)}] Processing: {example['instruction']}")
    try:
        result = run_inference(example['instruction'], example['image'])
        results.append(result)
        print(f"✓ Inference time: {result['inference_time_seconds']:.4f}s")
    except Exception as e:
        print(f"❌ Error: {e}")
        results.append({
            "instruction": example['instruction'],
            "error": str(e),
            "timestamp": time.time()
        })

# Save results
with open(output_file, 'w') as f:
    for result in results:
        f.write(json.dumps(result) + '\n')

print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)
print(f"✓ Processed: {len(results)} examples")
print(f"✓ Results JSON saved to: {output_file}")
print(f"✓ Visualizations saved to: inference_outputs/")

# Calculate average inference time
successful = [r for r in results if 'inference_time_seconds' in r]
if successful:
    avg_time = sum(r['inference_time_seconds'] for r in successful) / len(successful)
    print(f"✓ Average inference time: {avg_time:.4f}s")
    print(f"✓ Fastest: {min(r['inference_time_seconds'] for r in successful):.4f}s")
    print(f"✓ Slowest: {max(r['inference_time_seconds'] for r in successful):.4f}s")

print("\n📸 How to view results:")
print("   - Input images: See the ORIGINAL image in each visualization (left side)")
print("   - ECoT outputs: See the REASONING text in each visualization (right side)")
print("   - Individual files: Check inference_outputs/*_reasoning.png")
print("=" * 80)


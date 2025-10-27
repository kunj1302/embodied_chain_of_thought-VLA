"""
Test script to verify hardware can handle ECoT model.
This simply loads the model - if it works, your hardware is compatible.
"""
import os
from pathlib import Path

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

def test_hardware_capacity():
    print("=" * 80)
    print("Testing Hardware Capacity for ECoT Model")
    print("=" * 80)
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("❌ CUDA not available. Cannot run test.")
        return False
    
    device = "cuda"
    print(f"\n✓ CUDA available")
    print(f"✓ Device: {device}")
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Model configuration - check if cached locally first
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    old_format_path = cache_dir / "Embodied-CoT__ecot-openvla-7b-bridge"
    new_format_path = cache_dir / "models--Embodied-CoT--ecot-openvla-7b-bridge"
    
    if (old_format_path / "config.json").exists():
        model_path = str(old_format_path)
        print(f"\n📥 Loading model from local cache: {model_path}")
    else:
        model_path = "Embodied-CoT/ecot-openvla-7b-bridge"
        print(f"\n📥 Loading model: {model_path}")
    
    try:
        # Load processor
        print("\n[1/3] Loading processor...")
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        print("✓ Processor loaded")
        
        # Load model
        print("\n[2/3] Loading model...")
        if model_path.startswith(str(cache_dir)):
            print("📦 Using cached model files")
        else:
            print("⚠️  This may take a few minutes on first run (downloading ~7-14GB)...")
        
        vla = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
        print("✓ Model loaded successfully")
        
        # Test forward pass
        print("\n[3/3] Testing forward pass...")
        
        dummy_prompt = "A chat between a curious user and an artificial intelligence assistant. " + \
                       "The assistant gives helpful, detailed, and polite answers to the user's questions. " + \
                       "USER: What action should the robot take to test? ASSISTANT: TASK:"
        
        inputs = processor(dummy_prompt, images=[torch.randn(3, 224, 224)], return_tensors="pt")
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        
        # Forward pass
        with torch.no_grad():
            output = vla(**inputs)
        
        print("✓ Forward pass successful")
        
        # Memory stats
        print("\n" + "=" * 80)
        print("MEMORY USAGE:")
        print("=" * 80)
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1e9
            reserved = torch.cuda.memory_reserved(0) / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            print(f"✓ Allocated: {allocated:.2f} GB")
            print(f"✓ Reserved:  {reserved:.2f} GB")
            print(f"✓ Total GPU: {total:.2f} GB")
            print(f"✓ Usage:     {reserved/total*100:.1f}%")
        
        print("\n" + "=" * 80)
        print("✅ SUCCESS: Your hardware can handle the ECoT model!")
        print("=" * 80)
        return True
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n" + "=" * 80)
            print("❌ FAILED: CUDA out of memory")
            print("=" * 80)
            print("\nYour GPU does not have enough memory.")
            print("For inference with less memory, consider using the Colab notebook")
            print("which uses 4-bit quantization (~5-7GB VRAM).")
        else:
            print(f"\n❌ ERROR: {e}")
        return False
    
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_hardware_capacity()
    exit(0 if success else 1)

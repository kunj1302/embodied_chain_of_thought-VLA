"""
Test 4-bit quantization on your 8GB GPU
This mimics what the Colab notebook does.
"""
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

def test():
    print("=" * 80)
    print("Testing 4-bit Quantization (Colab-style)")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA not available")
        return False
    
    print(f"\n✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    model_path = "Embodied-CoT/ecot-openvla-7b-bridge"
    
    try:
        # Load processor
        print("\n📥 Loading processor...")
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        print("✓ Processor loaded")
        
        # Load model with 4-bit quantization
        print("\n📥 Loading model with 4-bit quantization...")
        print("⚠️  Takes ~2-3 minutes...")
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
        
        # Set environment to prevent automatic device mapping
        import os
        os.environ["ACCELERATE_USE_CPU"] = "0"
        
        vla = AutoModelForVision2Seq.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            max_memory={0: "7GiB"},  # Limit to 7GB on device 0
            trust_remote_code=True,
        )
        # BitsAndBytes handles device placement automatically - no .to() call needed
        print("✓ Model loaded successfully!")
        
        # Memory stats
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        print("\n" + "=" * 80)
        print("MEMORY USAGE:")
        print("=" * 80)
        print(f"✓ Allocated: {allocated:.2f} GB")
        print(f"✓ Reserved:  {reserved:.2f} GB")
        print(f"✓ Total GPU: {total:.2f} GB")
        print(f"✓ Usage:     {reserved/total*100:.1f}%")
        
        print("\n" + "=" * 80)
        print("✅ SUCCESS: 4-bit quantization works! You CAN run locally!")
        print("=" * 80)
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    test()


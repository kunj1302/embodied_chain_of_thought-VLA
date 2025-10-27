# Git Commit Guide

## Files Ready to Commit

The following files are safe to commit:
- `batch_inference.py` - Your batch inference script
- `download_bridge_images.py` - Bridge image downloader
- `extract_images_from_dataset.py` - Dataset extractor
- `embodied_cot_reasoning_example.py` - ECoT example
- `test_hardware_capacity.py` - Hardware test
- `test_quantization.py` - Quantization test
- `README.md` - Updated README
- `.gitignore` - New gitignore

## Files IGNORED (not committed)

The following files are NOT committed (per .gitignore):
- `inference_outputs/` (1.7MB) - ECoT visualization outputs
- `extracted_images/` - Extracted dataset images
- `inference_examples_from_dataset.json` - Dataset examples
- `inference_results.jsonl` - Results file
- `hugging_face_token.txt` - Your HuggingFace token (NEVER commit!)
- `output_reasoning.png` (450KB) - Output visualization

## To Commit Your Changes

```bash
# Check what will be committed
git status

# Add your new scripts
git add batch_inference.py download_bridge_images.py extract_images_from_dataset.py embodied_cot_reasoning_example.py test_hardware_capacity.py test_quantization.py .gitignore

# Commit
git commit -m "Add batch inference and image download scripts for ECoT"

# Push
git push origin main
```

## Important Notes

1. **NEVER commit** `hugging_face_token.txt` - it's in .gitignore
2. **NEVER commit** large images or outputs - they're ignored
3. Model checkpoints and .safetensors files are ignored
4. The test_obs.png (397KB) will be committed - it's small enough

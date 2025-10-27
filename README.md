# Robotic Control via Embodied Chain-of-Thought Reasoning

[![arXiv](https://img.shields.io/badge/arXiv-2407.08693-df2a2a.svg)](https://arxiv.org/pdf/2407.08693)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg?style=for-the-badge)](https://colab.research.google.com/drive/1CzRKin3T9dl-4HYBVtuULrIskpVNHoAH?usp=sharing)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow)](https://huggingface.co/Embodied-CoT)
[![Python](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org)
[![License](https://img.shields.io/github/license/TRI-ML/prismatic-vlms)](LICENSE)
[![Static Badge](https://img.shields.io/badge/Project-Page-a)](https://embodied-cot.github.io/)

[Michał Zawalski](https://michalzawalski.github.io/), [William Chen](https://verityw.github.io/), [Karl Pertsch](https://kpertsch.github.io/), [Oier Mees](https://www.oiermees.com/),  [Chelsea Finn](https://ai.stanford.edu/~cbfinn/), [Sergey Levine](https://people.eecs.berkeley.edu/~svlevine/)
<hr style="border: 2px solid gray;"></hr>

We present Embodied Chain-of-Thought Reasoning (ECoT): a novel approach for training robotic policies.
We train a vision-language-action model to generate reasoning steps in response to instructions and images before
choosing a robot action, enabling better performance, interpretability, and generalization.

Our codebase is built on top of [OpenVLA](https://github.com/openvla/openvla). We refer to it for the detailed
documentation of the code and dependencies.

**Important**: Before running any commands, make sure to activate the conda environment:
```bash
conda activate ecot
```

![](media/ecot_teaser.jpg)

## Quickstart

We provide a [Colab notebook](https://colab.research.google.com/drive/1CzRKin3T9dl-4HYBVtuULrIskpVNHoAH?usp=sharing) containing code for loading up our ECoT policy and using it to generate reasoning and actions in response to an observation. Loading the model for inference is easy:
```python
from transformers import AutoModelForVision2Seq, AutoProcessor

device = "cuda"
path_to_hf = "Embodied-CoT/ecot-openvla-7b-bridge"
processor = AutoProcessor.from_pretrained(path_to_hf, trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(path_to_hf, torch_dtype=torch.bfloat16).to(device)

observation = <ROBOT IMAGE OBSERVATION HERE>
instruction = <YOUR INSTRUCTION HERE>
prompt = "A chat between a curious user and an artificial intelligence assistant. " + \
    "The assistant gives helpful, detailed, and polite answers to the user's questions. " + \
    f"USER: What action should the robot take to {instruction.lower()}? ASSISTANT: TASK:"

inputs = processor(prompt, image).to(device, dtype=torch.bfloat16)
action, generated_ids = vla.predict_action(**inputs, unnorm_key="bridge_orig", max_new_tokens=1024)
generated_text = processor.batch_decode(generated_ids)[0]
```
The standard model in `torch.bfloat16` requires 16 GB of GPU memory, but using [bitsandbytes](https://huggingface.co/docs/bitsandbytes/main/en/index) and 4-bit quantization lowers memory usage to around 5 GB. See the Colab for more details.

## Training and Evaluation

To train the models, from scratch use the following command:

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 vla-scripts/train.py  \
  --vla.type "prism-dinosiglip-224px+mx-bridge"  \
  --data_root_dir <path to training data root>  \
  --run_root_dir <path to checkpoint saving directory>  \
  --wandb_project <wandb project name>  \
  --wandb_entity <wandb user name>
```

To evaluate the model on the WidowX robot,

```bash
python3 experiments/bridge/eval_model_in_bridge_env.py
  --model.type prism-dinosiglip-224px+7b
  --pretrained_checkpoint <path to checkpoint>
  --host_ip <robot interface IP>
  --port <robot interface port>
```

Additionally, we provide instructions for [converting, compiling, and evaluating our ECoT VLA with TensorRT-LLM](https://github.com/rail-berkeley/tensorrt-openvla), drastically improving its inference speeds while maintaining performance.

## Dataset of embodied features
The dataset of the embodied features and reasonings is available for download [here](https://huggingface.co/datasets/Embodied-CoT/embodied_features_bridge). During training, it is expected to be found under the `~/.cache/reasonings_dataset.json` path, which is the default location after downloading from Hugging Face. If you want to link the dataset from a different path, update the path [in this line](https://github.com/MichalZawalski/embodied-CoT/blob/6fc10881e1f686947518b2e9aa2f6e8e2b6cccfa/prismatic/vla/datasets/rlds/dataset.py#L60).

## Pretrained models

We release two ECoT models trained as part of our work, and the dataset of reasonings, available [on our
HuggingFace page](https://huggingface.co/Embodied-CoT):
- [`ecot-openvla-7b-bridge`](https://huggingface.co/Embodied-CoT/ecot-openvla-7b-bridge): The main model that we used
for most of our experiments. It was trained on the Bridge dataset annotated with the reasoning for 80k steps.
- [`ecot-openvla-7b-oxe`](https://huggingface.co/Embodied-CoT/ecot-openvla-7b-oxe): A policy that was initially trained
on the Open-X-Embodiment dataset actions, fine-tuned on the mixture of OXE action-only data and our reasonings for
Bridge for another 20k steps.
- [`embodied_features_bridge`](https://huggingface.co/Embodied-CoT/embodied_features_bridge): A dataset of the embodied
features and reasonings collected for Bridge demonstrations.

**Explicit Notes on Model Licensing & Commercial Use**: While all code in this repository is released under an MIT
License, our pretrained models may inherit restrictions from the underlying base models we use. Specifically, both the
above models are derived from Llama-2, and as such are subject to the
[Llama Community License](https://ai.meta.com/llama/license/).

---

## Installation

Set up the environment and dependencies:

```bash
# Create and activate conda environment
conda create -n ecot python=3.10 -y
conda activate ecot

# Install PyTorch with specific versions (adjust CUDA version for your system)
# Visit https://pytorch.org/get-started/previous-versions/ for PyTorch 2.2.0 with your CUDA version
# For CUDA 11.8:
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118

# Clone and install this repository
git clone https://github.com/MichalZawalski/embodied-CoT.git
cd embodied-CoT
pip install -e .

# Install stable versions of dependencies
pip install transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10

# Install Flash Attention 2 for training
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation
```

**Note**: If you encounter any version conflicts, the `pyproject.toml` file already specifies these stable versions as dependencies. The installation order above ensures proper compatibility.

For more details on dependencies and setup, see the original [OpenVLA](https://github.com/openvla/openvla) repository.

## Downloading Assets

After installation, you'll need to download the pretrained models and datasets. You have two options for downloading:

### Option 1: Automatic Download (Recommended for inference)

Models and datasets will be downloaded automatically when you use them in your code. For example, when you run the Quickstart code above, the model will be downloaded to your HuggingFace cache on first use.

### Option 2: Manual Download

If you want to download the assets manually before using them:

**Download pretrained models:**

```bash
# Download the main model
hf download Embodied-CoT/ecot-openvla-7b-bridge --local-dir ~/.cache/huggingface/hub/Embodied-CoT__ecot-openvla-7b-bridge

# Or download the OXE model
hf download Embodied-CoT/ecot-openvla-7b-oxe --local-dir ~/.cache/huggingface/hub/Embodied-CoT__ecot-openvla-7b-oxe
```

**Download the dataset of embodied features:**

First, authenticate with HuggingFace:
```bash
huggingface-cli login
# Or use: hf login
```

Then download the dataset (note: `--repo-type dataset` for datasets):
```bash
# Download the dataset to the default location
hf download Embodied-CoT/embodied_features_bridge --repo-type dataset --local-dir ~/.cache/datasets/Embodied-CoT__embodied_features_bridge
mv ~/.cache/datasets/Embodied-CoT__embodied_features_bridge/*.json ~/.cache/reasonings_dataset.json
```

Alternatively, you can download using Python:

First authenticate (if not already done):
```bash
huggingface-cli login
```

Then download:
```python
from huggingface_hub import hf_hub_download

# Download the dataset
hf_hub_download(
    repo_id="Embodied-CoT/embodied_features_bridge",
    repo_type="dataset",
    filename="reasonings_dataset.json",
    local_dir_use_symlinks=False,
    cache_dir="~/.cache/"
)
```

**Note**: If you downloaded the dataset to a different location, update the path in `prismatic/vla/datasets/rlds/dataset.py` at line 60.

## Hardware Capacity Testing

**Important**: The ECoT model requires ~14-16GB of GPU memory when loaded in full precision (bfloat16). 

If you have **< 14GB GPU**, the model won't fit in memory. Instead, use:
- **[Colab Notebook](https://colab.research.google.com/drive/1CzRKin3T9dl-4HYBVtuULrIskpVNHoAH?usp=sharing)** with 4-bit quantization (~5-7GB VRAM)

If you have **≥ 14GB GPU**, you can test locally:

```bash
# Make sure to activate the conda environment first
conda activate ecot

# Run the test
python test_hardware_capacity.py
```

This script will:
- Load the ECoT model in standard bfloat16 (~14-16GB memory)  
- Test a forward pass
- Report memory usage
- Confirm if your GPU can handle the model

## Repository Structure

High-level overview of repository/project file-tree:

+ `prismatic` - Package source; provides core utilities for model loading, training, data preprocessing, etc.
+ `experiments` - Code for evaluating the policies on a WidowX robot.
+ `vla-scripts/` - Core scripts for training, fine-tuning, and deploying VLAs.
+ `LICENSE` - All code is made available under the MIT License; happy hacking!
+ `Makefile` - Top-level Makefile (by default, supports linting - checking & auto-fix); extend as needed.
+ `pyproject.toml` - Full project configuration details (including dependencies), as well as tool configurations.
+ `README.md` - You are here!

---

#### Citation

If you find our code or models useful in your work, please cite [our paper](https://arxiv.org/pdf/2407.08693):

```bibtex
@article{Zawalski24-ecot,
    title={Robotic Control via Embodied Chain-of-Thought Reasoning},
    author={Michał Zawalski and William Chen and Karl Pertsch and Oier Mees and Chelsea Finn and Sergey Levine},
    journal={arXiv preprint arXiv:2407.08693},
    year={2024}
}
```

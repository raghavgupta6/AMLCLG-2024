# AMLCLG-2024

A machine learning solution for extracting entity values (weight, volume, dimensions, etc.) from product images using fine-tuned Qwen2-VL model for the Amazon ML Challenge 2024.

## Overview

This project tackles the challenge of extracting structured product information from images, which is crucial for e-commerce platforms where many products lack detailed textual descriptions. The solution uses a vision-language model to identify and extract key product attributes directly from product images.

## Features

- Fine-tuned Qwen2-VL-2B model for multimodal understanding
- QLoRA (Quantized Low-Rank Adaptation) for efficient training
- Custom data preprocessing and postprocessing pipelines
- Support for multiple entity types (weight, volume, dimensions, wattage, voltage, etc.)
- Automated unit standardization and validation

## Project Structure

```
├── clear_cache.py           # Cache management utilities
├── dataprep.py              # Data preparation scripts
├── filter_and_sample.py     # Data filtering and sampling
├── preprocess_train.py      # Training data preprocessing
├── postprocess.py           # Output postprocessing
├── inference.py             # Model inference script
├── finetune.ipynb          # Fine-tuning notebook
├── data/                    # Processed datasets
├── cache/                   # Model cache directory
├── saves/                   # Model checkpoints
└── LLaMA-Factory-main/     # Fine-tuning framework
```

## Dataset

**Note:** The dataset is not included in this repository due to size constraints.

### Obtaining the Dataset

Download the dataset from Kaggle:
**[Amazon ML Challenge 2024 Dataset](https://www.kaggle.com/datasets/abhishekgautam12/amazon-ml-challenge-2024)**

The `student_resource` folder contains:
- Training data (`dataset/train.csv`)
- Test data (`dataset/test.csv`)
- Product images
- Helper utilities (`src/utils.py`, `src/sanity.py`, `src/constants.py`)
- Sample code and outputs

Place the `student_resource` folder in the parent directory of this project.

### Dataset Structure

The dataset includes:
- **Training data**: Product images with labeled entity values
- **Test data**: Product images for prediction
- **Entity types**: item_weight, item_volume, voltage, wattage, dimensions, etc.
- **Image links**: Public URLs for downloading product images

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd Amazon-ML-Challenge-main
```

2. Create a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
cd LLaMA-Factory-main
pip install -e .
```

4. Download the dataset (see Dataset section above)

## Usage

### 1. Data Preprocessing

```bash
python preprocess_train.py
```

### 2. Fine-tuning

Open and run `finetune.ipynb` or use the command line:

```bash
cd LLaMA-Factory-main
llamafactory-cli train <config_file>
```

### 3. Inference

```bash
python inference.py
```

### 4. Postprocessing

```bash
python postprocess.py
```

## Model

This project uses the **Qwen2-VL-2B-Instruct** model, a state-of-the-art vision-language model capable of understanding both images and text. The model is fine-tuned using QLoRA for efficient training on consumer hardware.

### Model Features
- Multimodal understanding (vision + language)
- Efficient fine-tuning with QLoRA
- Optimized for entity extraction tasks
- Supports various product entity types

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers
- LLaMA-Factory
- CUDA-capable GPU (recommended)

See `requirements.txt` and `LLaMA-Factory-main/requirements.txt` for complete dependencies.

## Output Format

The model generates predictions in the format: `"value unit"`

Examples:
- `"2 gram"`
- `"12.5 centimetre"`
- `"2.56 ounce"`

Empty string `""` is returned when no valid entity is found.

## Validation

Use the provided sanity checker to validate your output:

```python
from student_resource.src.sanity import sanity_check
sanity_check(output_file_path, test_file_path)
```



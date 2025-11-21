# Load data
import pandas as pd
import os
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
from qwen_vl_utils import process_vision_info
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel, PeftConfig
import torch

# Paths adjusted for local Windows workspace
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STUDENT_RESOURCE_DIR = os.path.join(os.path.dirname(BASE_DIR), "student_resource")
DATASET_DIR = os.path.join(STUDENT_RESOURCE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images", "test_images")

CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Load the base model (Qwen2-VL-2B-Instruct)
model_name = "Qwen/Qwen2-VL-2B-Instruct"
print("Loading model")

device = "cuda" if torch.cuda.is_available() else "cpu"

model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto" if device == "cuda" else None,
    cache_dir=CACHE_DIR,
)

# Load the PEFT adapter (trained weights path inside LLaMA-Factory saves)
adapter_path = os.path.join(
    os.path.dirname(BASE_DIR),
    "Amazon-ML-Challenge-main",
    "LLaMA-Factory-main",
    "saves",
    "amazon_ml_qwen2vl",
    "lora",
    "sft"
)

# Load the PEFT config
peft_config = PeftConfig.from_pretrained(adapter_path)

# Load the model with the adapter
model = PeftModel.from_pretrained(model, adapter_path)
print("PEFT adapter loaded")

# Load the processor
processor = AutoProcessor.from_pretrained(model_name, cache_dir=CACHE_DIR, max_pixels=1280 * 28 * 28)
print("Loaded processor")

print("Loading data...")
df_full = pd.read_csv(os.path.join(DATASET_DIR, "test.csv"))
print(f"Data loaded. Total rows: {len(df_full)}")

# Use a random 1% subset of the test data
df = df_full.sample(frac=0.01, random_state=42).reset_index(drop=True)
print(f"Subsampled data to 1%: {len(df)} rows")

output_file = "data/test_inf.csv"
fieldnames = ['index', 'prediction']

# Initialize CSV file with headers if it doesn't exist
if not os.path.exists(output_file):
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

def process_chunk(chunk):
    messages = []
    for c in chunk.itertuples():
        image_name = c.image_link.split("/")[-1]
        message = [{
            "role": "user",
            "content": [
                {"type": "image", "image": os.path.join(IMAGES_DIR, image_name)},
                {"type": "text", "text": f"What is the {c.entity_name}?"}
            ]
        }]
        messages.append(message)

    texts = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)

    with torch.no_grad():  # Disable gradient calculation for inference
        generated_ids = model.generate(**inputs, max_new_tokens=128)  # Adjust token length based on needs

    # Trim input tokens from generated output
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_texts = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    # Format the result as a list of dictionaries
    results = [{'index': idx, 'prediction': txt.strip()} for idx, txt in zip(chunk["index"], output_texts)]
    
    return results

def write_to_file(results, output_file, fieldnames):
    with open(output_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerows(results)

# Example usage of processing chunks and writing to a file
chunk_size = 1  # Adjust based on your GPU memory
results_buffer = []

print("Starting processing...")
with ThreadPoolExecutor(max_workers=4) as executor:  # Adjust max_workers based on CPU/GPU capacity
    future_to_chunk = {executor.submit(process_chunk, df.iloc[i:i + chunk_size]): i for i in range(0, len(df), chunk_size)}

    for future in as_completed(future_to_chunk):
        try:
            chunk_results = future.result()
            results_buffer.extend(chunk_results)
            print(f"Processed {len(results_buffer)} items so far.")

            # Write to file every 20 processed items
            if len(results_buffer) >= 500:
                write_to_file(results_buffer, output_file, fieldnames)
                print(f"Wrote {len(results_buffer)} items to file.")
                results_buffer = []

        except Exception as e:
            print(f"Error processing chunk: {e}")
            continue

# Write any remaining results
if results_buffer:
    write_to_file(results_buffer, output_file, fieldnames)
    print(f"Wrote final {len(results_buffer)} items to file.")

print("Processing completed.")

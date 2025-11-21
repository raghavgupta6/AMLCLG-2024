import json
import random
import os
from PIL import Image
from tqdm import tqdm

# Paths
input_json_file = 'data/processed_train.json'
output_json_file = 'data/processed_train.json'
backup_json_file = 'data/processed_train_backup.json'

print("Loading dataset...")
with open(input_json_file, 'r') as f:
    dataset = json.load(f)

print(f"Total entries loaded: {len(dataset)}")

# Filter out entries with corrupt or missing images
valid_dataset = []
corrupt_count = 0
missing_count = 0

print("Validating images...")
for entry in tqdm(dataset, desc="Checking images"):
    image_path = entry['images'][0]
    
    # Check if image exists
    if not os.path.exists(image_path):
        missing_count += 1
        continue
    
    # Try to open the image to verify it's not corrupt
    try:
        with Image.open(image_path) as img:
            img.verify()  # Verify it's a valid image
        # Re-open to ensure it can be fully loaded
        with Image.open(image_path) as img:
            img.load()  # Actually load the image data
        valid_dataset.append(entry)
    except Exception as e:
        corrupt_count += 1
        print(f"Corrupt/invalid image: {image_path} - {str(e)}")

print(f"\nValidation complete:")
print(f"  Valid images: {len(valid_dataset)}")
print(f"  Missing images: {missing_count}")
print(f"  Corrupt images: {corrupt_count}")

# Randomly sample 10% of valid entries
sample_size = int(len(valid_dataset) * 0.10)
print(f"\nRandomly sampling {sample_size} entries (10% of valid dataset)...")

random.shuffle(valid_dataset)
sampled_dataset = valid_dataset[:sample_size]

print(f"Sampled dataset size: {len(sampled_dataset)}")

# Backup original file
print(f"\nBacking up original file to {backup_json_file}...")
os.rename(input_json_file, backup_json_file)

# Save the filtered and sampled dataset
print(f"Saving sampled dataset to {output_json_file}...")
with open(output_json_file, 'w') as f:
    json.dump(sampled_dataset, f, indent=4)

print(f"\n✓ Successfully created processed_train.json with {len(sampled_dataset)} randomized entries")
print(f"✓ Original file backed up to {backup_json_file}")

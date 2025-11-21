import shutil
import os

# Clear HuggingFace datasets cache
cache_dir = os.path.expanduser('~/.cache/huggingface/datasets')
print(f'Cache directory: {cache_dir}')
print(f'Exists: {os.path.exists(cache_dir)}')

if os.path.exists(cache_dir):
    try:
        # Calculate cache size
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(cache_dir):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
        
        print(f'Cache size: {total_size / (1024**3):.2f} GB')
        
        # Remove cache
        shutil.rmtree(cache_dir)
        print('✓ Cache cleared successfully!')
        
        # Recreate directory
        os.makedirs(cache_dir)
        print(f'✓ Created fresh cache directory at {cache_dir}')
    except Exception as e:
        print(f'Error clearing cache: {e}')
else:
    print('No cache directory found')

# Verify the actual dataset size
import json
dataset_path = 'Amazon-ML-Challenge-main/data/processed_train.json'
if os.path.exists(dataset_path):
    with open(dataset_path, 'r') as f:
        data = json.load(f)
    print(f'\n✓ Actual entries in processed_train.json: {len(data)}')
else:
    print(f'\nDataset not found at {dataset_path}')

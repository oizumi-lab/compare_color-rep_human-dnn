#%%
import os
import numpy as np
from PIL import Image
import itertools

# Image size (e.g., 224x224)
image_size = (224, 224)

# Generate 4096 RGB colors (R, G, B = 16x16x16)
values = np.linspace(0, 255, 16).astype(np.uint8)
colors = list(itertools.product(values, repeat=3))  # All 4096 combinations

# Output directory
current_dir = os.path.dirname(__file__)
output_dir = os.path.join(current_dir, 'monotone_images_rgb4096')
os.makedirs(output_dir, exist_ok=True)

# Save solid-color images in order
for i, rgb in enumerate(colors):
    img = Image.new('RGB', image_size, rgb)
    img.save(os.path.join(output_dir, f"{i:04d}.png"))  # Format: 0000.png ~ 4095.png

# %%

#%%
import os
import numpy as np
from PIL import Image

# Load hex codes
current_dir = os.path.dirname(__file__)
npy_path = os.path.join(current_dir, '../../data/Hex_code/new_color_order.npy')
color_code = np.load(npy_path)

n = 93
color_labels = color_code

def create_monotone_image(hex_color, size=(224, 224)):
    # Remove "#" if present
    hex_color = hex_color.lstrip('#')
    # Convert hex to RGB
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    # Create a new monotone image of the specified size
    img = Image.new('RGB', size, (r, g, b))
    return img

output_dir = os.path.join(current_dir, 'monotone_images')
os.makedirs(output_dir, exist_ok=True)
for i in range(n):
    # Generate monotone images
    img = create_monotone_image(color_labels[i])
    img.save(os.path.join(output_dir, f"{i}.png"))
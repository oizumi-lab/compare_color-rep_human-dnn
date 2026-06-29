#%%
import os
import numpy as np
import pickle

# Load the hexadecimal color codes from the npy file
current_dir = os.path.dirname(__file__)
npy_path = os.path.join(current_dir, '../data/Hex_code/new_color_order.npy')
color_code = np.load(npy_path)

# Function to convert a hexadecimal color code to RGB
def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')  # Strip the '#'
    return [int(hex_color[i:i+2], 16) for i in (0, 2, 4)]  # Split into R, G, B and convert to integers

# Convert the hexadecimal color codes to an RGB array
rgb_values = np.array([hex_to_rgb(color) for color in color_code])
rgb_values_normalized = rgb_values.astype(np.float32) / 255.0  # Convert to float32

Dict_model = {
    "Model": ["RGB-Input"],
    "Pretrain_Dataset": ["PCCS93"],
    "Last_Layer_Embeddings": [rgb_values_normalized]
}

#%% Save and load path using relative path
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../results/model_dictionaries/Dict_RGB_Input_PCCS93.pickle')

with open(path, 'wb') as handle:
    pickle.dump(Dict_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

# Load Dict_sup_ResNet from the pickle file
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)
# %%

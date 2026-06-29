#%%
import numpy as np
import itertools
import os
import pickle

# Generate 16 values per R, G, B channel (evenly spaced from 0 to 255) -> 4096 colors from all combinations
values = np.linspace(0, 255, 16).astype(np.uint8)
colors = list(itertools.product(values, repeat=3))  # [(R, G, B), ..., 4096 items]

# Normalize RGB values to float32 (0 to 1)
rgb_values = np.array(colors, dtype=np.float32) / 255.0  # shape: (4096, 3)

# Store the model information in dictionary form
Dict_model = {
    "Model": ["RGB-Input"],
    "Pretrain_Dataset": ["RGB4096"],
    "Last_Layer_Embeddings": [rgb_values]
}

#%% Save and load path using relative path
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../results/model_dictionaries_RGB4096/Dict_RGB_Input_RGB4096.pickle')

with open(path, 'wb') as handle:
    pickle.dump(Dict_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

# Load Dict_sup_ResNet from the pickle file
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)
# %%

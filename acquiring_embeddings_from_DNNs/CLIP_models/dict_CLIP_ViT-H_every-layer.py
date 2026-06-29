#%%
import open_clip
from PIL import Image
import torch
import numpy as np
import os
import pickle
#open_clip.list_pretrained()

#%% Prepare Model
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

n = 93
original_images = []
for i in range(n):
    img = Image.open(os.path.join(os.path.dirname(__file__), "monotone_images", f"{i}.png")).convert("RGB")
    original_images.append(img)

# Choose the architecture and pretrain dataset
Architectures = ['ViT-H-14']
Model_Name = ['CLIP_ViT-H-14']
Pretrain_Datasets = ['dfn5b']

# --- Hook setup ---
activations = {}

def get_activation(name):
    def hook(model, input, output):
        # Each block output of CLIP's VisionTransformer is (Batch, Seq_Len, Dim)
        # Extract only the [CLS] token at index 0
        activations[name] = output[:, 0].detach().cpu().numpy()
    return hook

# --- Model loading and initialization ---
model, _, preprocess = open_clip.create_model_and_transforms(Architectures[0], pretrained=Pretrain_Datasets[0])
model = model.to(device)
model.eval()

# Get the number of layers in the Vision Encoder (typically 12 for ViT-B-16)
num_layers = len(model.visual.transformer.resblocks)

# --- Register hooks (all layers) ---
for i in range(num_layers):
    layer_label = f"Layer_{i+1}"
    # Register on resblocks[i] following CLIP's structure
    model.visual.transformer.resblocks[i].register_forward_hook(get_activation(layer_label))

# --- Dynamic initialization of the result dictionary ---
Dict_model = {
    "Model": [],
    "Pretrain_Dataset": []
}
for i in range(1, num_layers + 1):
    Dict_model[f"Layer_{i}_Embeddings"] = []
Dict_model["Output_Embeddings"] = []

# --- Inference loop ---
for architecture, model_name, pretrain_dataset in zip(Architectures, Model_Name, Pretrain_Datasets):
    Dict_model["Model"].append(model_name)
    Dict_model["Pretrain_Dataset"].append(pretrain_dataset)

    # Preprocess the images (process all 93 colors at once)
    preprocess_images = [preprocess(img) for img in original_images]
    input_images = torch.stack(preprocess_images).to(device)

    with torch.no_grad():
        # Run encode_image. This fires the hooks on all layers.
        # latent_features is the final embedding in CLIP space (after projection)
        latent_features = model.encode_image(input_images)

    # Move each layer's output from activations into Dict_model
    for i in range(1, num_layers + 1):
        Dict_model[f"Layer_{i}_Embeddings"].append(activations[f"Layer_{i}"])

    # Store the final model output
    Dict_model["Output_Embeddings"].append(latent_features.cpu().numpy())

    # Free memory
    del input_images, latent_features
    torch.cuda.empty_cache()

#%%
# Save the dictionary to a pickle file
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../../results/model_dictionaries/Dict_CLIP_ViT-H_every-layer.pickle')
with open(path, 'wb') as handle:
    pickle.dump(Dict_model, handle, protocol=pickle.HIGHEST_PROTOCOL)
#%% Load the dictionary from the pickle file
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)

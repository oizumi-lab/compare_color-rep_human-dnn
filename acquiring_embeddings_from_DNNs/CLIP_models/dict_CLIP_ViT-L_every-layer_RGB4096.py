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

# Number of images / output directory
n = 4096
image_dir = os.path.join(os.path.dirname(__file__), "monotone_images_rgb4096")

# Load images
original_images = []
for i in range(n):
    img_path = os.path.join(image_dir, f"{i:04d}.png")
    img = Image.open(img_path).convert("RGB")
    original_images.append(img)

# Choose the architecture and pretrain dataset
Architectures = ['ViT-L-14']
Model_Name = ['CLIP_ViT-L-14']
Pretrain_Datasets = ['dfn2b']

# --- Hook setup ---
activations = {}
def get_activation(name):
    def hook(model, input, output):
        # Extract the [CLS] token from each CLIP ViT block output (Batch, Seq, Dim)
        activations[name] = output[:, 0].detach().cpu().numpy()
    return hook

# --- Initialize the result dictionary ---
Dict_model = {
    "Model": [],
    "Pretrain_Dataset": []
}

batch_size = 256

# --- Inference loop ---
for architecture, model_name, pretrain_dataset in zip(Architectures, Model_Name, Pretrain_Datasets):
    
    # 1. Load the model and register hooks
    model, _, preprocess = open_clip.create_model_and_transforms(architecture, pretrained=pretrain_dataset)
    model = model.to(device)
    model.eval()

    num_layers = len(model.visual.transformer.resblocks)
    
    # Prepare the dictionary keys dynamically
    for i in range(1, num_layers + 1):
        key = f"Layer_{i}_Embeddings"
        if key not in Dict_model:
            Dict_model[key] = []
    if "Output_Embeddings" not in Dict_model:
        Dict_model["Output_Embeddings"] = []

    # Register the hooks
    activations.clear()
    for i in range(num_layers):
        layer_label = f"Layer_{i+1}"
        model.visual.transformer.resblocks[i].register_forward_hook(get_activation(layer_label))

    # 2. Preprocess all images and convert to a tensor
    preprocess_images = [preprocess(img) for img in original_images]
    all_images_tensor = torch.stack(preprocess_images) # (4096, 3, 224, 224)

    # List to temporarily store the results of each batch
    temp_activations = {f'Layer_{i+1}': [] for i in range(num_layers)}
    temp_outputs = []

    # 3. Inference (batch processing)
    print(f"Starting batch inference for {model_name}...")
    for i in range(0, n, batch_size):
        batch = all_images_tensor[i:i+batch_size].to(device)
        
        with torch.no_grad():
            # Running encode_image fires the hooks on all layers
            latent_features = model.encode_image(batch)
        
        # Move each layer's data for the current batch into temp_activations
        for layer_idx in range(1, num_layers + 1):
            key = f"Layer_{layer_idx}"
            temp_activations[key].append(activations[key])
        
        # Save the final layer (output in CLIP space)
        temp_outputs.append(latent_features.cpu().numpy())
        
        print(f"  Processed {i + batch.size(0)} / {n}")

    # 4. Collect the results and store them in Dict_model
    Dict_model["Model"].append(model_name)
    Dict_model["Pretrain_Dataset"].append(pretrain_dataset)
    
    for i in range(1, num_layers + 1):
        key = f"Layer_{i}"
        combined_data = np.concatenate(temp_activations[key], axis=0)
        Dict_model[f"{key}_Embeddings"].append(combined_data)

    Dict_model["Output_Embeddings"].append(np.concatenate(temp_outputs, axis=0))

    # Free memory
    del model, all_images_tensor, temp_activations, temp_outputs
    torch.cuda.empty_cache()

#%%
# Save the dictionary to a pickle file
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../../results/model_dictionaries_RGB4096/Dict_CLIP_ViT-L_every-layer_RGB4096.pickle')
with open(path, 'wb') as handle:
    pickle.dump(Dict_model, handle, protocol=pickle.HIGHEST_PROTOCOL)
#%% Load the dictionary from the pickle file
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)

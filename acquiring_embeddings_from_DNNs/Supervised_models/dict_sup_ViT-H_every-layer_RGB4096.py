#%%
import torch
import os
import numpy as np
import torchvision
from torchvision import transforms
import pickle
import itertools
from torch.utils.data import DataLoader, TensorDataset
#%%
# Generate solid-color images for 4096 colors
def generate_uniform_rgb_image_tensor(image_size, dtype=torch.float32):
    # Take 16 evenly spaced values along each of the R, G, B axes (between 0 and 255)
    values = np.linspace(0, 255, 16).astype(np.uint8)
    colors = list(itertools.product(values, repeat=3))  # all combinations giving 4096 colors

    images = []
    for rgb in colors:
        image = np.full((image_size, image_size, 3), rgb, dtype=np.uint8)  # Generate a solid-color image
        images.append(image)

    images_np = np.array(images).astype(np.float32) / 255.0  # Normalize
    images_np = np.transpose(images_np, (0, 3, 1, 2))  # (N, H, W, C) → (N, C, H, W)
    return torch.tensor(images_np, dtype=dtype)


# Create normalized image tensors for size 224 and 518
images_518 = generate_uniform_rgb_image_tensor(image_size=518)
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
normalized_dataset_518 = normalize(images_518)


#%%
# --- Prepare the function and variables for the hook ---
activations = {}

def get_activation(name):
    def hook(model, input, output):
        # The ViT output is (Batch, Seq_Len, Dim), so extract only the [CLS] token
        activations[name] = output[:, 0].detach().cpu().numpy()
    return hook

# --- Model configuration ---
vit_h_14 = torchvision.models.vit_h_14(weights='DEFAULT')
vit_h_14.heads.head = torch.nn.Identity()

# --- Register hooks on all 12 layers at once ---
# Loop over each layer (0-11) in encoder.layers (Sequential)
num_layers = len(vit_h_14.encoder.layers)
for i in range(num_layers):
    layer_name = f'Layer_{i+1}'
    vit_h_14.encoder.layers[i].register_forward_hook(get_activation(layer_name))

# --- Prepare for inference ---
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Dynamically initialize the keys of Dict_model
Dict_model = {
    "Model": [],
    "Pretrain_Dataset": []
}
# Add keys from Layer_1 to Layer_12
for i in range(1, num_layers + 1):
    Dict_model[f"Layer_{i}_Embeddings"] = []
# Add a key for the final output
Dict_model["Output_Embeddings"] = []

# Set the batch size
batch_size = 256

# Inference loop
Input_Images = [normalized_dataset_518]
Model_name = [vit_h_14]
Model_Labels = ["sup_ViT-H-14"]
Pretrain_Datasets = ["ImageNet1k"]

for input_image, model_vit, label, pretrain_dataset in zip(Input_Images, Model_name, Model_Labels, Pretrain_Datasets):
    
    # 1. Prepare the DataLoader
    dataset = TensorDataset(input_image)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    Dict_model["Model"].append(label)
    Dict_model["Pretrain_Dataset"].append(pretrain_dataset)

    model = model_vit.to(device)
    model.eval()

    # Initialize containers to temporarily store the per-batch results
    # For each layer (1-24) and for Output
    temp_activations = {f'Layer_{i+1}': [] for i in range(num_layers)}
    temp_outputs = []

    # 2. Batched inference
    with torch.no_grad():
        for batch_idx, (images,) in enumerate(loader):
            input_batch = images.to(device)

            # Run inference (this fires the hooks on all layers)
            output_batch = model(input_batch)

            # Stash the current batch output captured by the hooks into temp_activations
            # Note: activations[name] is overwritten on the next batch, so a copy (list append) is needed here
            for i in range(1, num_layers + 1):
                layer_key = f'Layer_{i}'
                temp_activations[layer_key].append(activations[layer_key])

            # Save the final layer (Output) as well
            temp_outputs.append(output_batch.cpu().numpy())

            if (batch_idx + 1) % 4 == 0:
                print(f"Processed batch {batch_idx + 1}/{len(loader)}")

    # 3. Concatenate the accumulated batch results and store them in Dict_model
    print("Concatenating batch results...")

    for i in range(1, num_layers + 1):
        layer_key = f'Layer_{i}'
        # Concatenate the numpy arrays of each batch accumulated in the list along the sample axis (dim=0)
        combined_layer_data = np.concatenate(temp_activations[layer_key], axis=0)
        Dict_model[f"Layer_{i}_Embeddings"].append(combined_layer_data)

    # Concatenate Output
    combined_output_data = np.concatenate(temp_outputs, axis=0)
    Dict_model["Output_Embeddings"].append(combined_output_data)

    # Free memory
    del input_batch, output_batch, temp_activations, temp_outputs
    torch.cuda.empty_cache()

#%% Save and load path using relative path
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../../results/model_dictionaries_RGB4096/Dict_sup_ViT-H_every-layer_RGB4096.pickle')

with open(path, 'wb') as handle:
    pickle.dump(Dict_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

# Load Dict_sup_ViT from the pickle file
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)
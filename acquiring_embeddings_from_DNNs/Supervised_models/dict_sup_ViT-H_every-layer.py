#%%
import torch
import os
import numpy as np
import torchvision
from torchvision import transforms
import pickle
#%%
# Load hex codes
current_dir = os.path.dirname(__file__)
npy_path = os.path.join(current_dir, '../../data/Hex_code/new_color_order.npy')
color_code = np.load(npy_path)

# Generate normalized image tensors from a list of hex codes
def generate_image_tensor_from_hex_codes(hex_codes, image_size, dtype=torch.float32):
    images = []
    for code in hex_codes:
        rgb = [int(code[i:i+2], 16) for i in (1, 3, 5)]  # Convert hex to RGB
        image = np.full((image_size, image_size, 3), rgb, dtype=np.uint8)  # Create RGB image
        images.append(image)

    images_np = np.array(images).astype(np.float32) / 255.0  # Normalize to [0, 1]
    images_np = np.transpose(images_np, (0, 3, 1, 2))  # (N, H, W, C) → (N, C, H, W)
    return torch.tensor(images_np, dtype=dtype)


#%%
# Create normalized image tensors for size 224
images_518 = generate_image_tensor_from_hex_codes(color_code, 518)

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

# --- Inference loop ---
Input_Images = [normalized_dataset_518]
Model_name = [vit_h_14]
Model_Labels = ["sup_ViT-H-14"]
Pretrain_Datasets = ["ImageNet1k"]

for input_image, model_vit, label, pretrain_dataset in zip(Input_Images, Model_name, Model_Labels, Pretrain_Datasets):
    input_tensor = input_image.to(device)
    
    Dict_model["Model"].append(label)
    Dict_model["Pretrain_Dataset"].append(pretrain_dataset)
    
    model = model_vit.to(device)
    model.eval()
    
    with torch.no_grad():
        # Run inference. This fires the hooks on all layers and fills activations with values
        output_features = model(input_tensor)

    # Store the values of each layer captured by the hooks into the dictionary
    for i in range(1, num_layers + 1):
        Dict_model[f"Layer_{i}_Embeddings"].append(activations[f'Layer_{i}'])

    # Store the final model output
    Dict_model["Output_Embeddings"].append(output_features.cpu().numpy())

    # Free memory
    del input_tensor, output_features
    torch.cuda.empty_cache()

#%% Save and load path using relative path
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../../results/model_dictionaries/Dict_sup_ViT-H_every-layer.pickle')

with open(path, 'wb') as handle:
    pickle.dump(Dict_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

# Load Dict_sup_ViT-H_every-layer from the pickle file
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)
#%%
import numpy as np
import pickle
from gwot import GWAnalyzer
import os
#%matplotlib inline

# Build a relative path based on the location of the current script
current_dir = os.path.dirname(__file__)
base_path = os.path.join(current_dir, '../results/model_dictionaries')

# List of dictionary file names to load (without extension or prefix)
dict_names = [
    'Dict_Human_Behavior',
    'Dict_RGB_Input_PCCS93',
    'Dict_self_MAE_ViT-B_every-layer',
    'Dict_self_MAE_ViT-L_every-layer',
    'Dict_self_MAE_ViT-H_every-layer',
    'Dict_sup_ViT-B_every-layer',
    'Dict_sup_ViT-L_every-layer',
    'Dict_sup_ViT-H_every-layer',
    'Dict_CLIP_ViT-B_every-layer',
    'Dict_CLIP_ViT-L_every-layer',
    'Dict_CLIP_ViT-H_every-layer',
]

# Load each dictionary, define it as a global variable, and also append it to Candidates
raw_candidates = []
for name in dict_names:
    path = os.path.join(base_path, f'{name}.pickle')
    with open(path, 'rb') as f:
        globals()[name] = pickle.load(f)
        raw_candidates.append(globals()[name])

selection_criteria = {
    "Human": ["Last_Layer_Embeddings"],
    "RGB-Input": ["Last_Layer_Embeddings"],
    "self_MAE_ViT-B-16": ["Layer_2_Embeddings"],
    "self_MAE_ViT-L-16": ["Layer_2_Embeddings"],
    "self_MAE_ViT-H-14": ["Layer_2_Embeddings"],
    "sup_ViT-B-16": ["Layer_2_Embeddings"],
    "sup_ViT-L-16": ["Layer_2_Embeddings"],
    "sup_ViT-H-14": ["Layer_2_Embeddings"],
    "CLIP_ViT-B-16": ["Layer_2_Embeddings"],
    "CLIP_ViT-L-14": ["Layer_2_Embeddings"],
    "CLIP_ViT-H-14": ["Layer_2_Embeddings"]
}

Filtered_Candidates = []

for dict_data in raw_candidates:
    # Check each model in the dictionary
    # (typically one model per file, but loop over it given the structure)
    for i in range(len(dict_data["Model"])):
        model_name = dict_data["Model"][i]
        
        # Check whether this model is included in the defined criteria
        if model_name in selection_criteria:
            target_keys = selection_criteria[model_name]
            
            # Create a new minimal dictionary
            new_dict = {
                "Model": [model_name],
                "Pretrain_Dataset": [dict_data["Pretrain_Dataset"][i]]
            }
            
            # Copy only the embedding data for the specified layers
            for key in target_keys:
                if key in dict_data:
                    # Keep the data of the i-th model in list form
                    new_dict[key] = [dict_data[key][i]]
            
            Filtered_Candidates.append(new_dict)
#%%
# Class instantiation
analyzer = GWAnalyzer(Filtered_Candidates, results_dir='results', num_trials=1)
#%%
# Load and prepare the data
analyzer.load_data()
analyzer.compute_embeddings()


#%% Visualization of the RDM
for i in range(len(Filtered_Candidates)):
    model_name = Filtered_Candidates[i]["Model"][0]
    print(f"Visualizing dissimilarity matrix for {model_name}...")
    analyzer.visualize_dissimilarity_matrix(i, 
                                        save_fig=True, 
                                        title=None,
                                        show_title=False, 
                                        show_cbar_label=False, 
                                        show_palette_labels=False,
                                        save_dir="results/Dissimilarity_Matrix_second-layers_monotone")

#%% 2D-MDS visualization
element_indices = list(range(93))

analyzer.visualize_all_models_mds_2d(element_indices=element_indices,
                                     xlim=(-0.9, 0.9),
                                     ylim=(-0.9, 0.9),
                                     n_init=1000,
                                     marker_size=100,
                                     show_title=False, 
                                     title_fontsize=23,
                                     show_ax_labels=False, 
                                     show_ax_ticks=False,
                                     show_grid=False,
                                     save_fig=True)


#%% MDS3D

analyzer.animate_all_models_mds_3d(n_init=1000,
                                     marker_size=75,
                                     show_title=False, 
                                     title_fontsize=23,
                                     show_ax_labels=False, 
                                     show_ax_ticks=False,
                                     show_grid=False,
                                     xlim=(-0.8, 0.8),
                                     ylim=(-0.8, 0.8),
                                     zlim=(-0.8, 0.8),
                                     save_fig=True)
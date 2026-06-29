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

# Specify the reference data (Human/RGB-Input)
reference_criteria = {
    "Human": "Last_Layer_Embeddings",
    "RGB-Input": "Last_Layer_Embeddings",
}

# List of models per model family (determines the display order within the matrix)
family_model_order = [
    ["self_MAE_ViT-B-16", "self_MAE_ViT-L-16", "self_MAE_ViT-H-14"],
    ["sup_ViT-B-16",      "sup_ViT-L-16",      "sup_ViT-H-14"],
    ["CLIP_ViT-B-16",     "CLIP_ViT-L-14",     "CLIP_ViT-H-14"],
]
# Order of layers to display for each family (layer2 → output)
layer_order = ["Layer_2_Embeddings", "Output_Embeddings"]

# Build a lookup that maps a model name to (source dictionary, index)
model_lookup = {}
for dict_data in raw_candidates:
    for i in range(len(dict_data["Model"])):
        model_lookup[dict_data["Model"][i]] = (dict_data, i)

Filtered_Candidates = []

# 1. Add the reference data at the front
for ref_name, ref_key in reference_criteria.items():
    if ref_name in model_lookup:
        dict_data, i = model_lookup[ref_name]
        Filtered_Candidates.append({
            "Model": [ref_name],
            "Pretrain_Dataset": [dict_data["Pretrain_Dataset"][i]],
            ref_key: [dict_data[ref_key][i]],
        })

# 2. Per family, add in the order "layer2 for all models → output for all models"
for model_list in family_model_order:
    for layer_key in layer_order:
        for model_name in model_list:
            if model_name not in model_lookup:
                continue
            dict_data, i = model_lookup[model_name]
            if layer_key not in dict_data:
                continue
            Filtered_Candidates.append({
                "Model": [model_name],
                "Pretrain_Dataset": [dict_data["Pretrain_Dataset"][i]],
                layer_key: [dict_data[layer_key][i]],
            })
#%%
# Class instantiation
analyzer = GWAnalyzer(Filtered_Candidates, results_dir='results', num_trials=500000)
#%%
# Load and prepare the data
analyzer.load_data()
analyzer.compute_embeddings()
#%%
# Compute the Gromov-Wasserstein distance and transport plan
analyzer.compute_all_pairs_parallel_trials()
analyzer.save_results(method_name='compute_and_store_all_gw_trials_parallel', sample_name='PCCS93_second_and_output')
analyzer.load_results(method_name='compute_and_store_all_gw_trials_parallel', sample_name='PCCS93_second_and_output')


#%%
rsa = analyzer.compute_rsa(correlation_type='pearson')
np.fill_diagonal(rsa, 1)

alignment_accuracies = analyzer.generate_best_alignment_matrix()
np.fill_diagonal(alignment_accuracies, 100)

#%%
analyzer.visualize_similarity_matrix(rsa,
                                     annot=False,
                                     vmin=0,
                                     vmax=1,
                                     fmt=".2f",
                                     show_title=False,
                                     fig_title="RSA of Human Behavior and Models",
                                     show_tick_labels=False,
                                     reorder=True,
                                     show_xy_labels=False,
                                     show_colorbar_label=False,
                                     colorbar_label="Pearson correlation coefficient",
                                     save_fig=True,
                                     fig_name='PCCS93_second_and_output_monotone_RSA')




analyzer.visualize_similarity_matrix(alignment_accuracies,
                                     annot=False,
                                     vmin=0,
                                     vmax=100,
                                     fmt=".3g",
                                     show_title=False,
                                     fig_title="GWOT of Human Behavior and Models",
                                     show_tick_labels=False,
                                     reorder=True,
                                     show_xy_labels=False,
                                     show_colorbar_label=False,
                                     colorbar_label="Top-1 Matching Rate",
                                     save_fig=True,
                                     fig_name='PCCS93_second_and_output_monotone_gwot_5')

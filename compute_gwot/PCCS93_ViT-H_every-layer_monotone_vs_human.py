#%%
import numpy as np
import pickle
from gwot import GWAnalyzer
import os

# Build a relative path based on the location of the current script
current_dir = os.path.dirname(__file__)
base_path = os.path.join(current_dir, '../results/model_dictionaries')

# List of dictionary file names to load (without extension or prefix)
dict_names = [
    'Dict_Human_Behavior',
    'Dict_RGB_Input_PCCS93',
    'Dict_self_MAE_ViT-H_every-layer',
    'Dict_sup_ViT-H_every-layer',
    'Dict_CLIP_ViT-H_every-layer',
]

# Load each dictionary, define it as a global variable, and also append it to Candidates
Candidates = []
for name in dict_names:
    path = os.path.join(base_path, f'{name}.pickle')
    with open(path, 'rb') as f:
        globals()[name] = pickle.load(f)
        Candidates.append(globals()[name])


#%%
# Class instantiation
analyzer = GWAnalyzer(Candidates, results_dir='results', num_trials=500000)
#%%
# Load and prepare the data
analyzer.load_data()
analyzer.compute_embeddings()
#%%
# Compute the Gromov-Wasserstein distance and transport plan
analyzer.compute_one_vs_all_parallel_trials(target_index=0)
analyzer.save_results(method_name='compute_and_store_human_vs_all_gw_trials_parallel', sample_name='PCCS93_ViT-H_every-layer_vs_human')
analyzer.load_results(method_name='compute_and_store_human_vs_all_gw_trials_parallel', sample_name='PCCS93_ViT-H_every-layer_vs_human')


#%%
rsa = analyzer.compute_rsa(correlation_type='pearson')
np.fill_diagonal(rsa, 1)

alignment_accuracies = analyzer.generate_best_alignment_matrix()
np.fill_diagonal(alignment_accuracies, 100)

#%%
analyzer.plot_layerwise_progression(
    reference_model_name="Human_Behavior",
    alignment_matrix=rsa,
    fix_ylim=(0, 1),
    show_title=False,
    show_xlabel=False,
    show_ylabel=False,
    show_xticklabels=False,
    figsize=(13, 6),
    save_fig=False,
    fig_name='results_PCCS93_ViT-H_every-layer_RSA_vs_Human_Behavior'
)

analyzer.plot_layerwise_progression(
    reference_model_name="Human_Behavior",
    alignment_matrix=alignment_accuracies,
    fix_ylim=(0, 100),
    chance_level=1.08,
    show_title=False,
    show_xlabel=False,
    show_ylabel=False,
    show_xticklabels=False,
    figsize=(13, 6),
    save_fig=False,
    fig_name='results_PCCS93_ViT-H_every-layer_GWOT_vs_Human_Behavior_5e5'
)

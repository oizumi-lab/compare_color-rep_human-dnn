import numpy as np
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed
import ot
import os
import pickle
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple
from matplotlib.patches import Patch
import re
from sklearn.manifold import MDS
from multiprocessing import Pool
from functools import partial
from matplotlib.animation import FuncAnimation

# Resolve resource paths relative to this file so the code runs from any clone location.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Bundled 93-color palette ordering used throughout the visualizations.
COLOR_ORDER_PATH = os.path.join(_REPO_ROOT, "data", "Hex_code", "new_color_order.npy")
# Default root directory for generated figures and animations.
FIGURE_OUTPUT_DIR = os.path.join(_REPO_ROOT, "results")


class GWAnalyzer:
    def __init__(self, Candidates, results_dir='results', num_trials=1):
        self.Candidates = Candidates
        self.results_dir = results_dir
        self.num_trials = num_trials
        self.Dict_Models = {
            "Model_Name": [],
            "Model_Embedding": []
        }
        self.model_names = []
        self.model_name_to_index = {}
        self.model_embeddings = []
        self.results_dict = {}
        self.num_models = 0

    def load_data(self):
        """
        Automatically collect information for all layers from the model dictionaries.
        Fixed so that reference data such as Human and RGB are not given any redundant suffix.
        """
        self.Dict_Models = {
            "Model_Name": [],
            "Model_Embedding": []
        }

        for Dict_model in self.Candidates:
            for i in range(len(Dict_model["Model"])):
                model_base = Dict_model["Model"][i]
                dataset = Dict_model["Pretrain_Dataset"][i]
                
                # Extract all keys that contain "Embedding"
                embedding_keys = [k for k in Dict_model.keys() if k.endswith("_Embeddings") or k == "Embeddings"]

                # Define the sort priority (inherited from the previous logic)
                def get_sort_priority(key):
                    numbers = re.findall(r'\d+', key)
                    if numbers:
                        return (0, int(numbers[0]))
                    special_priority = {
                        "First_Layer_Embeddings": 1,
                        "Middle_Layer_Embeddings": 2,
                        "Last_Layer_Embeddings": 3,
                        "Output_Embeddings": 4,
                        "Embeddings": 5
                    }
                    return (1, special_priority.get(key, 99))

                sorted_keys = sorted(embedding_keys, key=get_sort_priority)

                for k in sorted_keys:
                    embedding = Dict_model[k][i]
                    suffix = k.replace("_Embeddings", "")
                    
                    # --- Begin name cleanup ---
                    
                    # 1. Handle the case where the dataset name is None or an empty string
                    ds_label = f"_{dataset}" if dataset and str(dataset) != 'None' else ""
                    
                    # 2. Determine whether this is reference data (Human or RGB)
                    # If the model name contains specific keywords, do not append the layer name
                    is_reference = any(ref in model_base for ref in ["Human", "RGB", "Input"])
                    
                    if is_reference or suffix == "Embeddings":
                        # Keep the name simple (e.g., Human_Behavior)
                        model_full_name = f"{model_base}{ds_label}"
                    else:
                        # For models, append the layer name (e.g., sup_ViT-B-16_ImageNet1k_Layer_1)
                        model_full_name = f"{model_base}{ds_label}_{suffix}"
                    
                    # Avoid duplicate registration (e.g., when Human data has multiple keys)
                    if model_full_name not in self.Dict_Models["Model_Name"]:
                        self.Dict_Models["Model_Name"].append(model_full_name)
                        self.Dict_Models["Model_Embedding"].append(embedding)

        self.model_names = self.Dict_Models["Model_Name"]
        self.Disim_model = self.Dict_Models["Model_Embedding"]
        self.model_name_to_index = {name: idx for idx, name in enumerate(self.model_names)}
        self.num_models = len(self.model_names)
        
        print(f"✅ Loaded {self.num_models} model-layer combinations.")
        

    def prepare_human_data(self):
        # Build a similarity matrix from the human behavioral data
        dist_hmn = cdist(self.hmn_embds, self.hmn_embds, metric="euclidean")
        self.disim_hmn = dist_hmn / np.max(dist_hmn)
        self.vec_hmn = self.disim_hmn[np.triu_indices(self.disim_hmn.shape[0], k=1)]
        self.indices = np.triu_indices(self.disim_hmn.shape[0], k=1)

    
    def Disim_Mat_Model(self, embeddings):
        """Compute the dissimilarity matrix."""
        dist_embds = cdist(embeddings, embeddings, metric="euclidean")
        disim_model = dist_embds / np.max(dist_embds)
        return disim_model

    def compute_embeddings(self, n_jobs=-1):
        """Process the embedding data in parallel."""
        print("Computing model embeddings with parallel processing...")
        # Integrate tqdm into Parallel
        self.model_embeddings = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(self.Disim_Mat_Model)(embeddings) for embeddings in self.Disim_model
        )
        print("Model embeddings have been computed.")

    def compute_all_pairs_parallel_trials(self, tol_rel=1e-9, tol_abs=1e-9, max_iter=1e4):
        """
        For every model pair, run all trials in parallel.

        The outer loop processes the pairs in order, and the per-pair computation (inner)
        parallelizes the trials to utilize all CPU cores.

        Args:
            tol_rel, tol_abs, max_iter: Parameters for ot.gromov.gromov_wasserstein.
        """
        if not self.model_embeddings:
            print("Error: Model embeddings have not been computed. Please run `compute_embeddings` first.")
            return

        # Clear the previous computation results
        self.results_dict.clear()
        
        # Build the list of all model pairs to be computed
        model_pairs = [(i, j) for i in range(self.num_models) for j in range(i + 1, self.num_models)]
        num_total_pairs = len(model_pairs)
        print(f"Starting computation for {num_total_pairs} pairs in total.")
        print("-" * 30)

        # 1. Outer loop: process model pairs one at a time, in order (sequential execution)
        for pair_idx, (i, j) in enumerate(model_pairs):
            
            print(f"▶ Pair {pair_idx + 1}/{num_total_pairs}: starting computation for ({self.model_names[i]} vs {self.model_names[j]})...")

            # Prepare the data for the two models to be compared
            C1 = self.model_embeddings[i]
            n = C1.shape[0]
            p = np.ones(n) / n

            C2 = self.model_embeddings[j]
            m = C2.shape[0]
            q = np.ones(m) / m

            # Helper function that computes a single trial (run in parallel)
            def compute_one_trial(trial_num: int):
                np.random.seed(trial_num)
                random_C = np.random.rand(n, m)
                epsilon = 1e-1
                random_G = ot.sinkhorn(p, q, random_C, epsilon)
                gw, log = ot.gromov.gromov_wasserstein(
                    C1, C2, p, q, loss_fun='square_loss', log=True, G0=random_G, 
                    tol_rel=tol_rel, tol_abs=tol_abs, max_iter=max_iter
                )
                n_T, m_T = gw.shape
                min_dim = min(n_T, m_T)
                accuracy = np.trace(gw[:min_dim, :min_dim])
                total_mass = np.sum(gw)
                if not np.isclose(total_mass, 1.0):
                    accuracy /= total_mass
                accuracy *= 100
                distance = np.sqrt(log['gw_dist']) / 2
                return distance, accuracy

            # 2. Inner step: parallelize the trials (utilize all CPU cores)
            trial_numbers = range(1, self.num_trials + 1)
            # Set verbose=0 to suppress the per-trial progress display
            results = Parallel(n_jobs=-1, verbose=0)(
                delayed(compute_one_trial)(trial) for trial in trial_numbers
            )

            # Unpack the results into two lists
            all_gw_distances, all_alignment_accuracies = zip(*results)
            
            # Save the results into the class dictionary
            key = f"{self.model_names[i]}_vs_{self.model_names[j]}"
            self.results_dict[key] = {
                'source': self.model_names[i],
                'source_index': i,
                'target': self.model_names[j],
                'target_index': j,
                'all_gw_distances': list(all_gw_distances),
                'all_alignment_accuracies': list(all_alignment_accuracies)
            }
            print(f"✅ Computation for pair {pair_idx + 1}/{num_total_pairs} complete.")
            print("-" * 30)

        print("All computations are complete.")


    def compute_one_vs_all_parallel_trials(self, target_index: int, tol_rel=1e-9, tol_abs=1e-9, max_iter=1e4):
            """
            For the single model specified by the argument (target_index) paired with every other model,
            run all trials in parallel.

            Args:
                target_index (int): Index of the model at the center of the computation.
                tol_rel, tol_abs, max_iter: Parameters for ot.gromov.gromov_wasserstein.
            """
            if not self.model_embeddings:
                print("Error: Model embeddings have not been computed. Please run `compute_embeddings` first.")
                return
            if not (0 <= target_index < self.num_models):
                print(f"Error: Index ({target_index}) is invalid. Please specify a value in the range 0 to {self.num_models-1}.")
                return

            # ▼▼▼ Changed from here ▼▼▼
            # Build the list of pairs between the specified model (target_index) and all other models
            model_pairs = []
            for other_index in range(self.num_models):
                if other_index == target_index:
                    continue
                # Always assign the smaller index to i and the larger to j
                i = min(target_index, other_index)
                j = max(target_index, other_index)
                model_pairs.append((i, j))
            
            # Remove duplicate pairs (just in case)
            model_pairs = sorted(list(set(model_pairs)))
            # ▲▲▲ Changed up to here ▲▲▲

            num_total_pairs = len(model_pairs)
            print(f"Starting computation for {num_total_pairs} pairs for the target model '{self.model_names[target_index]}'.")
            print("-" * 30)

            # 1. Outer loop: process model pairs one at a time, in order (sequential execution)
            for pair_idx, (i, j) in enumerate(model_pairs):
                
                print(f"▶ Pair {pair_idx + 1}/{num_total_pairs}: starting computation for ({self.model_names[i]} vs {self.model_names[j]})...")

                # Prepare the data for the two models to be compared
                C1 = self.model_embeddings[i]
                n = C1.shape[0]
                p = np.ones(n) / n

                C2 = self.model_embeddings[j]
                m = C2.shape[0]
                q = np.ones(m) / m

                # Helper function that computes a single trial (run in parallel)
                def compute_one_trial(trial_num: int):
                    np.random.seed(trial_num)
                    random_C = np.random.rand(n, m)
                    epsilon = 1e-1
                    random_G = ot.sinkhorn(p, q, random_C, epsilon)
                    gw, log = ot.gromov.gromov_wasserstein(
                        C1, C2, p, q, loss_fun='square_loss', log=True, G0=random_G, 
                        tol_rel=tol_rel, tol_abs=tol_abs, max_iter=max_iter
                    )
                    n_T, m_T = gw.shape
                    min_dim = min(n_T, m_T)
                    accuracy = np.trace(gw[:min_dim, :min_dim])
                    total_mass = np.sum(gw)
                    if not np.isclose(total_mass, 1.0):
                        accuracy /= total_mass
                    accuracy *= 100
                    distance = np.sqrt(log['gw_dist']) / 2
                    return distance, accuracy

                # 2. Inner step: parallelize the trials (utilize all CPU cores)
                trial_numbers = range(1, self.num_trials + 1)
                results = Parallel(n_jobs=-1, verbose=0)(
                    delayed(compute_one_trial)(trial) for trial in trial_numbers
                )

                # Unpack the results into two lists
                all_gw_distances, all_alignment_accuracies = zip(*results)
                
                # Save the results into the class dictionary
                key = f"{self.model_names[i]}_vs_{self.model_names[j]}"
                self.results_dict[key] = {
                    'source': self.model_names[i],
                    'source_index': i,
                    'target': self.model_names[j],
                    'target_index': j,
                    'all_gw_distances': list(all_gw_distances),
                    'all_alignment_accuracies': list(all_alignment_accuracies)
                }
                print(f"✅ Computation for pair {pair_idx + 1}/{num_total_pairs} complete.")
                print("-" * 30)

            print(f"All computations for the target model '{self.model_names[target_index]}' are complete.")
            
            
    def save_results(self, method_name='', sample_name=''):
        os.makedirs(self.results_dir, exist_ok=True)
        all_results = {
            'model_names': self.model_names,
            'model_name_to_index': self.model_name_to_index,
            'results_dict': self.results_dict
        }
        # Include the method name in the file name
        if method_name:
            method_name = f'_{method_name}'
        else:
            method_name = ''
        if sample_name:
            sample_name = f'_{sample_name}'
        else:
            sample_name = ''
        filename = os.path.join(self.results_dir, f'all_results_num-init={self.num_trials}{method_name}{sample_name}.pkl')
        with open(filename, 'wb') as f:
            pickle.dump(all_results, f)

    def load_results(self, method_name='', sample_name=''):
        if method_name:
            method_name = f'_{method_name}'
        else:
            method_name = ''
        if sample_name:
            sample_name = f'_{sample_name}'
        else:
            sample_name = ''
        filename = os.path.join(self.results_dir, f'all_results_num-init={self.num_trials}{method_name}{sample_name}.pkl')
        with open(filename, 'rb') as f:
            all_results = pickle.load(f)
        # Update the class attributes
        self.model_names = all_results['model_names']
        self.model_name_to_index = all_results['model_name_to_index']
        self.results_dict = all_results['results_dict']
        self.num_models = len(self.model_names)

    def compute_rsa(self, correlation_type='spearman'):
        from scipy.stats import spearmanr, pearsonr
        rsa = np.zeros((self.num_models, self.num_models))
        
        for i in range(self.num_models):
            disim_mdl_i = self.model_embeddings[i]
            vec_mdl_i = disim_mdl_i[np.triu_indices(disim_mdl_i.shape[0], k=1)]
            
            for j in range(i + 1, self.num_models):
                disim_mdl_j = self.model_embeddings[j]
                vec_mdl_j = disim_mdl_j[np.triu_indices(disim_mdl_j.shape[0], k=1)]

                if correlation_type == 'spearman':
                    # Compute Spearman's rank correlation
                    rho, _ = spearmanr(vec_mdl_i, vec_mdl_j)
                elif correlation_type == 'pearson':
                    # Compute Pearson's correlation coefficient
                    rho, _ = pearsonr(vec_mdl_i, vec_mdl_j)
                else:
                    raise ValueError("correlation_type must be 'spearman' or 'pearson'.")

                # Assign the distance into the matrix
                rsa[i, j] = rho
                rsa[j, i] = rho
                
        # Set the diagonal elements to None
        np.fill_diagonal(rsa, None)

        return rsa

    def generate_best_alignment_matrix(self):
            """
            Extract the alignment accuracy at the point where the GW distance is minimized for each model pair,
            and generate a matrix.
            """
            # Use float as the matrix dtype so that NaN can be stored
            alignment_accuracies = np.zeros((self.num_models, self.num_models), dtype=float)

            if not self.results_dict:
                print("No data available. Please run the computation first.")
                return alignment_accuracies

            # Loop over the result of each pair in self.results_dict
            for key, result in self.results_dict.items():
                # 1. Get the indices and the data lists for all trials
                i = result['source_index']
                j = result['target_index']
                all_distances = result['all_gw_distances']
                all_accuracies = result['all_alignment_accuracies']

                # 2. Find the index of the trial with the minimum GW distance
                # np.argmin returns the index of the element with the minimum value in a list or array
                min_gwd_index = np.argmin(all_distances)

                # 3. Use that index to get the corresponding alignment accuracy
                best_accuracy = all_accuracies[min_gwd_index]

                # 4. Store the value at the corresponding position in the matrix
                alignment_accuracies[i, j] = best_accuracy
                alignment_accuracies[j, i] = best_accuracy # Symmetric, so store it on the opposite side as well
            
            return alignment_accuracies

    def visualize_similarity_matrix(
        self,
        matrix,
        model_names=None,
        fig_title="Similarity Matrix",
        xlabel="Models",
        ylabel="Models",
        colorbar_label=None,
        annot=True,
        fmt=".2f",
        reorder=False,
        save_fig=False,
        fig_name=None,
        show_title: bool = True,
        show_xy_labels: bool = True,
        show_colorbar_label: bool = True,
        show_tick_labels: bool = True,
        indices_to_show=None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None
    ):
        """
        Visualize the similarity matrix as a heatmap.
        [New feature] Use the indices_to_show argument to specify particular rows/columns to display.

        Args:
            (existing arguments omitted)
            indices_to_show (list of int, optional): 
                List of row/column indices to display. If None, all elements are displayed.
        """

        if model_names is None:
            model_names = self.model_names

        # [New feature] Slice the matrix and model names by the specified indices
        if indices_to_show is not None:
            # Use np.ix_ to extract the rows and columns of the specified indices
            matrix = matrix[np.ix_(indices_to_show, indices_to_show)]
            # Filter model_names accordingly as well
            model_names = [model_names[i] for i in indices_to_show]

        # Get the category information of the models
        model_categories = [name.split('_')[0] for name in model_names]

        if reorder:
            desired_category_order = []
            for category in model_categories:
                if category not in desired_category_order:
                    desired_category_order.append(category)
            category_order_dict = {category: idx for idx, category in enumerate(desired_category_order)}
            model_info = list(zip(model_names, model_categories, range(len(model_names))))
            model_info_sorted = sorted(model_info, key=lambda x: (category_order_dict[x[1]], x[2]))
            sorted_indices = [info[2] for info in model_info_sorted]
            matrix = matrix[np.ix_(sorted_indices, sorted_indices)]
            model_names = [info[0] for info in model_info_sorted]
            model_categories = [info[1] for info in model_info_sorted]
        else:
            model_categories = [name.split('_')[0] for name in model_names]

        # Color settings
        unique_categories = list(dict.fromkeys(model_categories))
        category_color_dict = {
            'Human': 'darkorange',
            'self': 'cornflowerblue',
            'sup': 'lightcoral',
            'CLIP': 'mediumaquamarine',
            'RGB-Input': 'darkviolet'
        }
        x_label_colors = [category_color_dict.get(cat.split('_')[0], 'black') for cat in model_names]
        y_label_colors = [category_color_dict.get(cat.split('_')[0], 'black') for cat in model_names]

        # Draw the heatmap
        plt.figure(figsize=(20, 16))
        ax = sns.heatmap(
            matrix,
            xticklabels=model_names if show_tick_labels else False,
            yticklabels=model_names if show_tick_labels else False,
            annot=annot, annot_kws={"size": 15}, fmt=fmt, cmap="Blues",
            square=True, cbar_kws={'shrink': 1, 'pad': 0.01},
            vmin=vmin, vmax=vmax
        )

        if show_title:
            plt.title(fig_title, fontsize=30, weight='black')
        
        if show_xy_labels:
            plt.xlabel(f"{xlabel}", fontsize=25, weight='black')
            plt.ylabel(f"{ylabel}", fontsize=25, weight='black')

        if show_tick_labels:
            for label, color in zip(ax.get_xticklabels(), x_label_colors):
                label.set_color(color)
            for label, color in zip(ax.get_yticklabels(), y_label_colors):
                label.set_color(color)

        if ax.collections and hasattr(ax.collections[0], 'colorbar') and ax.collections[0].colorbar:
            colorbar = ax.collections[0].colorbar
            if colorbar_label and show_colorbar_label:
                colorbar.set_label(colorbar_label, fontsize=25, weight='black', labelpad=25)
                colorbar.ax.yaxis.label.set_rotation(270)
                colorbar.ax.yaxis.set_label_position('right')
            colorbar.ax.tick_params(labelsize=30, labelcolor='black')
            for label in colorbar.ax.get_yticklabels():
                label.set_fontweight('black')

        category_boundaries = [i for i, (cat1, cat2) in enumerate(zip(model_categories, model_categories[1:]), 1) if cat1 != cat2]
        for boundary in category_boundaries:
            plt.axvline(boundary, color='black', lw=5, ls='--')
            plt.axhline(boundary, color='black', lw=5, ls='--')

        plt.xticks(fontsize=20, rotation=90, weight='black')
        plt.yticks(fontsize=20, weight='black')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
        plt.tight_layout()

        if save_fig and fig_name:
            plt.savefig(f'{fig_name}.svg', format='svg', bbox_inches="tight")

        plt.show()
        
    def plot_RSA_against_model(self,
                            reference_model_name,
                            correlation_type='pearson',
                            fix_ylim: Optional[Tuple[float, float]] = None,
                            save_fig: bool = False,
                            fig_name: Optional[str] = None,
                            indices_to_show: Optional[List[int]] = None, # [New feature] Added argument
                            show_title: bool = True,
                            show_xlabel: bool = True,
                            show_ylabel: bool = True,
                            show_xticklabels: bool = True,
                            figsize: Tuple[float, float] = (13, 10)):
        """
        [Changed] Visualize the correlation with the specified model as a bar chart.
        [New feature] Use the indices_to_show argument to specify particular models to display.
        
        Args:
            (existing arguments omitted)
            indices_to_show (list of int, optional): 
                List of original indices of the models to display as bars.
                If None, all models except the reference model are displayed.
            (existing arguments omitted)
        """
        if reference_model_name not in self.model_name_to_index:
            raise ValueError(f"{reference_model_name} not found in model_name_to_index.")
        
        ref_idx = self.model_name_to_index[reference_model_name]
        
        rsa = self.compute_rsa(correlation_type=correlation_type)
        RSA = rsa[ref_idx, :]

        # --- [New feature] Filter the models and scores to display ---
        if indices_to_show is None:
            # If indices_to_show is not specified, behave as before
            model_names = [name for i, name in enumerate(self.model_names) if i != ref_idx]
            alignment_accuracy = [acc for i, acc in enumerate(RSA) if i != ref_idx]
        else:
            # If indices_to_show is specified, extract those that match the indices and are not the reference model
            model_names = [name for i, name in enumerate(self.model_names) if i != ref_idx and i in indices_to_show]
            alignment_accuracy = [acc for i, acc in enumerate(RSA) if i != ref_idx and i in indices_to_show]

        # --- Category classification and colors (the logic below is unchanged) ---
        categories = ['RGB-Input', 'DKL-Input', 'CIELAB-Input', 'CIECAM16-Input', 'self', 'sup', 'CLIP']
        category_colors = {
            'RGB-Input': 'darkviolet',        # Existing RGB color model (reference)
            'DKL-Input': 'mediumpurple',      # Newly added color models (all three the same color)
            'CIELAB-Input': 'mediumpurple',
            'CIECAM16-Input': 'mediumpurple',
            'self': 'cornflowerblue',
            'sup': 'lightcoral',
            'CLIP': 'mediumaquamarine'
        }

        colors = [category_colors.get(name.split('_')[0], "gray") for name in model_names]

        category_ranges = {}
        for cat in categories:
            indices = [i for i, name in enumerate(model_names) if cat in name]
            if indices:
                category_ranges[cat] = (min(indices), max(indices) + 1)

        # --- Plot ---
        fig, ax = plt.subplots(figsize=figsize)
        for category, (start, end) in category_ranges.items():
            ax.axvspan(start - 0.5, end - 0.5, color=category_colors[category], alpha=0.13, linewidth=0)

        ax.bar(model_names, alignment_accuracy, color=colors)

        if fix_ylim is not None:
            ax.set_ylim(*fix_ylim)

        ax.set_xticks(np.arange(len(model_names)))
        
        if show_xticklabels:
            ax.set_xticklabels(model_names, rotation=90, fontsize=15, weight='black')
        else:
            ax.set_xticklabels([])
            
        plt.yticks(fontsize=15, weight='black')
        
        if show_xlabel:
            ax.set_xlabel('Models', fontsize=20, weight='black')
        
        if show_ylabel:
            ax.set_ylabel('Correlation', fontsize=20, weight='black')
        
        if show_title:
            ax.set_title(f'Human vs Models', fontsize=24, weight='black')

        legend_labels = {
            'RGB-Input': 'RGB input',
            'DKL-Input': 'etc',
            'CIELAB-Input': 'etc',
            'CIECAM16-Input': 'etc',
            'self': 'Self-Supervised',
            'sup': 'Supervised',
            'CLIP': 'CLIP'
        }
        legend_elements = [
            Patch(facecolor=color, label=legend_labels.get(cat_name, cat_name))
            for cat_name, color in category_colors.items()
        ]
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), fontsize=18)
        plt.tight_layout()
        
        if save_fig and fig_name:
            plt.savefig(f'{fig_name}.svg', format='svg', bbox_inches="tight")
        
        plt.show()

        print("Values of each bar (alignment_accuracy):")
        print(np.array(alignment_accuracy))
        
    def plot_alignment_from_matrix(self,
                                    reference_model_name: str,
                                    alignment_matrix: np.ndarray,
                                    chance_level: Optional[float] = None,
                                    fix_ylim: Optional[Tuple[float, float]] = None,
                                    save_fig: bool = False,
                                    fig_name: Optional[str] = None,
                                    indices_to_show: Optional[List[int]] = None,
                                    show_title: bool = True,           # [Added]
                                    show_xlabel: bool = True,          # [Added]
                                    show_ylabel: bool = True,          # [Added]
                                    show_xticklabels: bool = True,     # [Added]
                                    figsize: Tuple[float, float] = (13, 10)): # [Added]
        """
        [Changed] Plot the alignment scores as a bar chart based on an external matrix.
        Detailed display control is available, including title, axis labels, and figure size.

        Args:
            (existing arguments omitted)
            show_title (bool): If True, display the chart title.
            show_xlabel (bool): If True, display the X-axis label.
            show_ylabel (bool): If True, display the Y-axis label.
            show_xticklabels (bool): If True, display the model-name labels on the X-axis.
            figsize (tuple): Specify the figure size as (width, height).
        """
        if reference_model_name not in self.model_name_to_index:
            raise ValueError(f"{reference_model_name} not found in model_name_to_index.")
        
        num_models = len(self.model_names)
        if alignment_matrix.shape != (num_models, num_models):
            raise ValueError(f"The shape of the input matrix is {alignment_matrix.shape}, but the expected shape is ({num_models}, {num_models}).")
            
        ref_idx = self.model_name_to_index[reference_model_name]
        scores_row = alignment_matrix[ref_idx, :]

        if indices_to_show is None:
            model_names = [name for i, name in enumerate(self.model_names) if i != ref_idx]
            alignment_scores = [score for i, score in enumerate(scores_row) if i != ref_idx]
        else:
            model_names = [name for i, name in enumerate(self.model_names) if i != ref_idx and i in indices_to_show]
            alignment_scores = [score for i, score in enumerate(scores_row) if i != ref_idx and i in indices_to_show]

        # --- Category classification and drawing ---
        categories = ['RGB-Input', 'DKL-Input', 'CIELAB-Input', 'CIECAM16-Input', 'self', 'sup', 'CLIP']
        category_colors = {
            'RGB-Input': 'darkviolet',        # Existing RGB color model (reference)
            'DKL-Input': 'mediumpurple',      # Newly added color models (all three the same color)
            'CIELAB-Input': 'mediumpurple',
            'CIECAM16-Input': 'mediumpurple',
            'self': 'cornflowerblue',
            'sup': 'lightcoral',
            'CLIP': 'mediumaquamarine'
        }

        colors = []
        for name in model_names:
            model_cat = name.split('_')[0]
            colors.append(category_colors.get(model_cat, "gray"))

        category_ranges = {}
        for cat in categories:
            indices = [i for i, name in enumerate(model_names) if cat == name.split('_')[0]]
            if indices:
                category_ranges[cat] = (min(indices), max(indices) + 1)

        # [Changed] Specify figsize via an argument
        fig, ax = plt.subplots(figsize=figsize)
        for category, (start, end) in category_ranges.items():
            ax.axvspan(start - 0.5, end - 0.5, color=category_colors[category], alpha=0.13, linewidth=0)

        ax.bar(model_names, alignment_scores, color=colors)

        if chance_level is not None:
            ax.axhline(y=chance_level, color='black', linestyle='--', label=f'Chance Rate ({chance_level})', linewidth=3)

        if fix_ylim is not None:
            ax.set_ylim(*fix_ylim)

        ax.set_xticks(np.arange(len(model_names)))
        
        # --- [Changed] Display control starts here ---
        if show_xticklabels:
            ax.set_xticklabels(model_names, rotation=90, fontsize=15, weight='black')
        else:
            ax.set_xticklabels([])

        if show_xlabel:
            ax.set_xlabel('Models', fontsize=20, weight='black')
            
        plt.yticks(fontsize=15, weight='black')
        
        if show_ylabel:
            ax.set_ylabel('Top-1 matching rate', fontsize=20, weight='black')
            
        if show_title:
            ax.set_title(f'Human vs Models', fontsize=24, weight='black')
        # --- Display control ends here ---

        legend_labels = {
            'RGB-Input': 'RGB input',
            'DKL-Input': 'etc',
            'CIELAB-Input': 'etc',
            'CIECAM16-Input': 'etc',
            'self': 'Self-Supervised',
            'sup': 'Supervised',
            'CLIP': 'CLIP'
        }
        legend_elements = [Patch(facecolor=color, label=legend_labels.get(cat_name, cat_name)) for cat_name, color in category_colors.items()]
        
        if chance_level is not None:
            legend_elements.append(plt.Line2D([0], [0], color='black', linestyle='--', label=f'Chance Rate'))

        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), fontsize=18)
        plt.tight_layout()
        
        if save_fig and fig_name:
            plt.savefig(f'{fig_name}.svg', format='svg', bbox_inches="tight")
        
        plt.show()

        print("Values of each bar:")
        print(np.array(alignment_scores))
        

    def plot_layerwise_progression(self,
                                        reference_model_name: str,
                                        alignment_matrix: np.ndarray,
                                        chance_level: Optional[float] = None,
                                        fix_ylim: Optional[Tuple[float, float]] = None,
                                        save_fig: bool = False,
                                        fig_name: Optional[str] = None,
                                        indices_to_show: Optional[List[int]] = None,
                                        show_title: bool = True,
                                        show_xlabel: bool = True,
                                        show_ylabel: bool = True,
                                        show_xticklabels: bool = True,
                                        figsize: Tuple[float, float] = (13, 10)):
            """
            Overlay each training paradigm (overlaid line plot).
            The x-axis is unified to common layer numbers, drawn starting from RGB-Input.
            """
            if reference_model_name not in self.model_name_to_index:
                raise ValueError(f"{reference_model_name} not found in model_name_to_index.")
            
            num_models = len(self.model_names)
            if alignment_matrix.shape != (num_models, num_models):
                raise ValueError(f"The shape of the input matrix is {alignment_matrix.shape}, but the expected shape is ({num_models}, {num_models}).")
                
            ref_idx = self.model_name_to_index[reference_model_name]
            scores_row = alignment_matrix[ref_idx, :]

            # Filtering
            if indices_to_show is None:
                active_indices = [i for i in range(len(self.model_names)) if i != ref_idx]
            else:
                active_indices = [i for i in indices_to_show if i != ref_idx and i < len(self.model_names)]

            # --- Define common layer labels ---
            # Build the order RGB, L1, L2, ..., Output
            max_layer = 0
            for idx in active_indices:
                name = self.model_names[idx]
                nums = re.findall(r'Layer_(\d+)', name)
                if nums:
                    max_layer = max(max_layer, int(nums[0]))
            
            common_x_labels = ["RGB"] + [f"L{i}" for i in range(1, max_layer + 1)] + ["Output"]
            x_ticks = np.arange(len(common_x_labels))

            # --- Reorganize the data (group by paradigm) ---
            category_colors = {
                'RGB-Input': 'darkviolet',
                'self': 'cornflowerblue',
                'sup': 'lightcoral',
                'CLIP': 'mediumaquamarine'
            }
            
            plot_data = {cat: [None] * len(common_x_labels) for cat in category_colors.keys() if cat != 'RGB-Input'}
            rgb_score = None

            for idx in active_indices:
                name = self.model_names[idx]
                score = scores_row[idx]
                
                if 'RGB-Input' in name:
                    rgb_score = score
                    continue
                
                # Identify the paradigm (self, sup, CLIP)
                paradigm = name.split('_')[0]
                if paradigm not in plot_data: continue
                
                # Identify the layer index
                if 'Layer_' in name:
                    lnum = int(re.findall(r'Layer_(\d+)', name)[0])
                    plot_data[paradigm][lnum] = score # Index [1] onward of common_x_labels are L1, L2...
                elif 'Output' in name:
                    plot_data[paradigm][-1] = score # The last element is Output

            # Set the starting point (RGB) for each paradigm
            for paradigm in plot_data:
                plot_data[paradigm][0] = rgb_score

            # Create the plot
            fig, ax = plt.subplots(figsize=figsize)

            # Draw the lines overlaid
            for paradigm, y_values in plot_data.items():
                # Extract and draw only the non-None points
                valid_indices = [i for i, v in enumerate(y_values) if v is not None]
                if valid_indices:
                    ax.plot([x_ticks[i] for i in valid_indices], 
                            [y_values[i] for i in valid_indices], 
                            marker='o', color=category_colors[paradigm], 
                            linewidth=4, markersize=10, label=paradigm)

            if chance_level is not None:
                ax.axhline(y=chance_level, color='black', linestyle='--', label=f'Chance Rate ({chance_level})', linewidth=3)

            if fix_ylim is not None:
                ax.set_ylim(*fix_ylim)

            ax.set_xticks(x_ticks)
            if show_xticklabels:
                ax.set_xticklabels(common_x_labels, fontsize=15, weight='black')
            else:
                ax.set_xticklabels([])

            if show_xlabel:
                ax.set_xlabel('Layers', fontsize=20, weight='black')
                
            plt.yticks(fontsize=15, weight='black')
            
            if show_ylabel:
                ax.set_ylabel('Top-1 matching rate', fontsize=20, weight='black')
                
            if show_title:
                ax.set_title(f'Human vs Models', fontsize=24, weight='black')

            legend_labels = {
                'RGB-Input': 'RGB input',
                'self': 'Self-Supervised',
                'sup': 'Supervised',
                'CLIP': 'CLIP'
            }
            
            # Create the legend
            legend_elements = []
            for paradigm in ['self', 'sup', 'CLIP']:
                legend_elements.append(plt.Line2D([0], [0], marker='o', color=category_colors[paradigm], 
                                                label=legend_labels[paradigm], linewidth=4))
            
            if chance_level is not None:
                legend_elements.append(plt.Line2D([0], [0], color='black', linestyle='--', label='Chance Rate'))

            ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), fontsize=18)
            plt.tight_layout()
            
            if save_fig and fig_name:
                plt.savefig(f'{fig_name}.svg', format='svg', bbox_inches="tight")
            
            plt.show()

            print("Per-paradigm data used in the plot:")
            for paradigm, vals in plot_data.items():
                print(f"{paradigm}: {vals}")

    def plot_layerwise_progression_ResNet(self,
                                        reference_model_name: str,
                                        alignment_matrix: np.ndarray,
                                        chance_level: Optional[float] = None,
                                        fix_ylim: Optional[Tuple[float, float]] = None,
                                        save_fig: bool = False,
                                        fig_name: Optional[str] = None,
                                        indices_to_show: Optional[List[int]] = None,
                                        show_title: bool = True,
                                        show_xlabel: bool = True,
                                        show_ylabel: bool = True,
                                        show_xticklabels: bool = True,
                                        figsize: Tuple[float, float] = (13, 10)):
            """
            ResNet-family models in the Kataoka-layer format (Maxpool + Bottleneck 0,1 of each layer + Output)
            are overlaid. The x-axis has 11 points (RGB, Maxpool, L1_B0, L1_B1, ..., L4_B1, Output).
            """
            if reference_model_name not in self.model_name_to_index:
                raise ValueError(f"{reference_model_name} not found in model_name_to_index.")

            num_models = len(self.model_names)
            if alignment_matrix.shape != (num_models, num_models):
                raise ValueError(f"The shape of the input matrix is {alignment_matrix.shape}, but the expected shape is ({num_models}, {num_models}).")

            ref_idx = self.model_name_to_index[reference_model_name]
            scores_row = alignment_matrix[ref_idx, :]

            # Filtering
            if indices_to_show is None:
                active_indices = [i for i in range(len(self.model_names)) if i != ref_idx]
            else:
                active_indices = [i for i in indices_to_show if i != ref_idx and i < len(self.model_names)]

            # --- Define common X-axis labels (11 points) ---
            # 0: RGB, 1: Maxpool, 2-9: L{i}_B{j} (i=1..4, j=0,1), 10: Output
            num_layers = 4
            num_bottlenecks = 2
            common_x_labels = ["RGB", "Maxpool"]
            for i in range(1, num_layers + 1):
                for j in range(num_bottlenecks):
                    common_x_labels.append(f"L{i}_B{j}")
            common_x_labels.append("Output")
            x_ticks = np.arange(len(common_x_labels))

            # Helper for mapping position indices
            def bottleneck_position(layer_num: int, bottleneck_num: int) -> int:
                return 2 + (layer_num - 1) * num_bottlenecks + bottleneck_num

            # --- Reorganize the data (group by paradigm) ---
            category_colors = {
                'RGB-Input': 'darkviolet',
                'self': 'cornflowerblue',
                'sup': 'lightcoral',
                'CLIP': 'mediumaquamarine'
            }

            plot_data = {cat: [None] * len(common_x_labels) for cat in category_colors.keys() if cat != 'RGB-Input'}
            rgb_score = None

            for idx in active_indices:
                name = self.model_names[idx]
                score = scores_row[idx]

                if 'RGB-Input' in name:
                    rgb_score = score
                    continue

                # Identify the paradigm (self, sup, CLIP)
                paradigm = name.split('_')[0]
                if paradigm not in plot_data:
                    continue

                # Identify the position: Maxpool / Layer_i_Bottleneck_j / Output
                if name.endswith('_Maxpool'):
                    plot_data[paradigm][1] = score
                elif 'Bottleneck_' in name:
                    m = re.search(r'Layer_(\d+)_Bottleneck_(\d+)', name)
                    if m:
                        li, bj = int(m.group(1)), int(m.group(2))
                        plot_data[paradigm][bottleneck_position(li, bj)] = score
                elif name.endswith('_Output'):
                    plot_data[paradigm][-1] = score

            # Set the starting point (RGB) for each paradigm
            for paradigm in plot_data:
                plot_data[paradigm][0] = rgb_score

            # Create the plot
            fig, ax = plt.subplots(figsize=figsize)

            for paradigm, y_values in plot_data.items():
                valid_indices = [i for i, v in enumerate(y_values) if v is not None]
                if valid_indices:
                    ax.plot([x_ticks[i] for i in valid_indices],
                            [y_values[i] for i in valid_indices],
                            marker='o', color=category_colors[paradigm],
                            linewidth=4, markersize=10, label=paradigm)

            if chance_level is not None:
                ax.axhline(y=chance_level, color='black', linestyle='--', label=f'Chance Rate ({chance_level})', linewidth=3)

            if fix_ylim is not None:
                ax.set_ylim(*fix_ylim)

            ax.set_xticks(x_ticks)
            if show_xticklabels:
                ax.set_xticklabels(common_x_labels, fontsize=13, weight='black', rotation=45, ha='right')
            else:
                ax.set_xticklabels([])

            if show_xlabel:
                ax.set_xlabel('Layers', fontsize=20, weight='black')

            plt.yticks(fontsize=15, weight='black')

            if show_ylabel:
                ax.set_ylabel('Top-1 matching rate', fontsize=20, weight='black')

            if show_title:
                ax.set_title(f'Human vs Models', fontsize=24, weight='black')

            legend_labels = {
                'RGB-Input': 'RGB input',
                'self': 'Self-Supervised',
                'sup': 'Supervised',
                'CLIP': 'CLIP'
            }

            legend_elements = []
            for paradigm in ['self', 'sup', 'CLIP']:
                legend_elements.append(plt.Line2D([0], [0], marker='o', color=category_colors[paradigm],
                                                label=legend_labels[paradigm], linewidth=4))

            if chance_level is not None:
                legend_elements.append(plt.Line2D([0], [0], color='black', linestyle='--', label='Chance Rate'))

            ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), fontsize=18)
            plt.tight_layout()

            if save_fig and fig_name:
                plt.savefig(f'{fig_name}.svg', format='svg', bbox_inches="tight")

            plt.show()

            print("Per-paradigm data used in the plot:")
            for paradigm, vals in plot_data.items():
                print(f"{paradigm}: {vals}")

    def plot_layerwise_progression_multiple(self,
                                                reference_model_name: str,
                                                alignment_matrix: np.ndarray,
                                                chance_level: Optional[float] = None,
                                                fix_ylim: Optional[Tuple[float, float]] = None,
                                                save_fig: bool = False,
                                                fig_name: Optional[str] = None,
                                                indices_to_show: Optional[List[int]] = None,
                                                show_title: bool = True,
                                                show_xlabel: bool = True,
                                                show_ylabel: bool = True,
                                                show_xticklabels: bool = True,
                                                figsize: Tuple[float, float] = (13, 10)):
                """
                Overlay each training paradigm. Multiple models are distinguished by line style, and the legend is shown at the top right.
                """
                if reference_model_name not in self.model_name_to_index:
                    raise ValueError(f"{reference_model_name} not found in model_name_to_index.")
                
                num_models = len(self.model_names)
                if alignment_matrix.shape != (num_models, num_models):
                    raise ValueError(f"The shape of the input matrix is {alignment_matrix.shape}, but the expected shape is ({num_models}, {num_models}).")
                    
                ref_idx = self.model_name_to_index[reference_model_name]
                scores_row = alignment_matrix[ref_idx, :]

                # Filtering
                if indices_to_show is None:
                    active_indices = [i for i in range(len(self.model_names)) if i != ref_idx]
                else:
                    active_indices = [i for i in indices_to_show if i != ref_idx and i < len(self.model_names)]

                # --- Define common layer labels ---
                max_layer = 0
                for idx in active_indices:
                    name = self.model_names[idx]
                    nums = re.findall(r'Layer_(\d+)', name)
                    if nums:
                        max_layer = max(max_layer, int(nums[0]))
                
                common_x_labels = [str(i) for i in range(max_layer + 2)]
                x_ticks = np.arange(len(common_x_labels))

                # --- Reorganize the data ---
                category_colors = {
                    'RGB-Input': 'darkviolet',
                    'self': 'cornflowerblue',
                    'sup': 'lightcoral',
                    'CLIP': 'mediumaquamarine'
                }
                
                plot_data = {cat: {} for cat in category_colors.keys() if cat != 'RGB-Input'}
                rgb_score = None

                for idx in active_indices:
                    name = self.model_names[idx]
                    score = scores_row[idx]
                    
                    if 'RGB-Input' in name:
                        rgb_score = score
                        continue
                    
                    paradigm = name.split('_')[0]
                    if paradigm not in plot_data: continue
                    
                    model_id = re.sub(r'(_Layer_\d+|_Output|_Last_Layer)$', '', name)
                    if model_id not in plot_data[paradigm]:
                        plot_data[paradigm][model_id] = [None] * len(common_x_labels)
                    
                    if 'Layer_' in name:
                        lnum = int(re.findall(r'Layer_(\d+)', name)[0])
                        plot_data[paradigm][model_id][lnum] = score
                    elif 'Output' in name or 'Last_Layer' in name:
                        plot_data[paradigm][model_id][-1] = score

                for paradigm in plot_data:
                    for m_id in plot_data[paradigm]:
                        plot_data[paradigm][m_id][0] = rgb_score

                # Create the plot
                fig, ax = plt.subplots(figsize=figsize)
                linestyles = ['-', ':']

                # Initialize the handle list for the legend
                legend_elements = [Patch(facecolor=category_colors['RGB-Input'], label='RGB input')]

                # Draw the lines overlaid
                for paradigm, models in plot_data.items():
                    for i, (model_id, y_values) in enumerate(models.items()):
                        valid_indices = [i for i, v in enumerate(y_values) if v is not None]
                        if valid_indices:
                            ls = linestyles[i % len(linestyles)]
                            
                            # Explicitly create a Line2D proxy to ensure it appears in the legend
                            line_proxy = plt.Line2D([0], [0], color=category_colors[paradigm], 
                                                    linestyle=ls, linewidth=4, marker='o', 
                                                    markersize=10, label=model_id)
                            
                            ax.plot([x_ticks[j] for j in valid_indices], 
                                    [y_values[j] for j in valid_indices], 
                                    marker='o', color=category_colors[paradigm], 
                                    linestyle=ls, linewidth=4, markersize=10)
                            
                            legend_elements.append(line_proxy)

                if chance_level is not None:
                    ax.axhline(y=chance_level, color='black', linestyle='--', linewidth=3)
                    # Create a proxy for Chance Rate as well
                    chance_proxy = plt.Line2D([0], [0], color='black', linestyle='--', 
                                            linewidth=3, label=f'Chance Rate ({chance_level})')
                    legend_elements.append(chance_proxy)

                if fix_ylim is not None:
                    ax.set_ylim(*fix_ylim)

                ax.set_xticks(x_ticks)
                if show_xticklabels:
                    ax.set_xticklabels(common_x_labels, fontsize=15, weight='black')
                else:
                    ax.set_xticklabels([])

                if show_xlabel:
                    ax.set_xlabel('Layers', fontsize=20, weight='black')
                    
                plt.yticks(fontsize=15, weight='black')
                
                if show_ylabel:
                    ax.set_ylabel('Top-1 matching rate', fontsize=20, weight='black')
                    
                if show_title:
                    ax.set_title(f'Human vs Models', fontsize=24, weight='black')

                # Show the legend at the top right inside the axes
                ax.legend(handles=legend_elements, loc='upper right', fontsize=18)
                plt.tight_layout()
                
                if save_fig and fig_name:
                    plt.savefig(f'{fig_name}.svg', format='svg', bbox_inches="tight")
                
                plt.show()

                print("Per-model data used in the plot:")
                for paradigm, models in plot_data.items():
                    for m_id, vals in models.items():
                        print(f"{m_id}: {vals}")

    def add_averaged_model(self, indices: List[int], new_model_name: str) -> int:
            """
            Average the layers at the specified indices, add the result, and return its new index.
            """
            if not self.model_embeddings:
                raise ValueError("Please run compute_embeddings first.")

            # Compute the averaged matrix
            matrices_to_average = [self.model_embeddings[idx] for idx in indices]
            averaged_matrix = np.mean(matrices_to_average, axis=0)
            
            # Append to the lists
            self.model_names.append(new_model_name)
            self.model_embeddings.append(averaged_matrix)
            
            # Update the index bookkeeping
            new_index = len(self.model_names) - 1
            self.model_name_to_index[new_model_name] = new_index
            self.num_models = len(self.model_names)
            
            print(f"✅ Added averaged model: {new_model_name} (Index: {new_index})")
            return new_index


    def isolate_models(self, indices: List[int]):
            """
            Restrict the analysis targets to only the models at the specified indices (remove the others from the lists).
            """
            # Rebuild the names and matrices in the specified order
            self.model_names = [self.model_names[i] for i in indices]
            self.model_embeddings = [self.model_embeddings[i] for i in indices]
            
            # Reset the internal bookkeeping variables
            self.model_name_to_index = {name: idx for idx, name in enumerate(self.model_names)}
            self.num_models = len(self.model_names)
            
            print(f"🔥 Restricted the analysis targets. Current targets: {self.model_names}")


    def visualize_all_models_mds_2d(self, save_fig=False, show_title=False,
                                    show_ax_labels=False, show_ax_ticks=False,
                                    marker_size=50, colors=None, element_indices=None, n_init=4,
                                    xlim=None, ylim=None, show_grid=True,
                                    save_combined_fig=False, combined_fig_name="MDS_2D_all_models.svg",
                                    title_fontsize=None, connect_indices=None):
        """
        Generate a 2D MDS plot for every loaded model.
        [New feature] By passing a list of lists to connect_indices, you can draw multiple independent closed loops.

        Args:
            (existing arguments omitted)
            connect_indices (list or list of lists, optional): 
                Specify the original indices of the elements you want to connect with a line.
                - A single list: draw one closed loop.
                - A list of lists: draw an independent closed loop for each list.
        """
        if not self.model_names:
            print("Model data has not been loaded. Please run .load_data() first.")
            return

        total_models = len(self.model_names)
        print(f"Starting processing of {total_models} models in total...")

        # --- Preparation ---
        base_colors = colors
        if base_colors is None:
            try:
                color_code_new = np.load(COLOR_ORDER_PATH)
                base_colors = sns.color_palette(color_code_new, n_colors=93)
            except FileNotFoundError:
                print("Warning: Color palette file not found. Using a default palette.")
                base_colors = sns.color_palette("hls", 93)
        
        base_colors_np = np.array(base_colors)
        save_dir = os.path.join(FIGURE_OUTPUT_DIR, "MDS_Visualizations_2D")
        os.makedirs(save_dir, exist_ok=True)
        
        def get_line_coords(embedding_mds, all_indices, line_indices):
            processed_indices_list = all_indices if all_indices is not None else list(range(len(embedding_mds)))
            plot_indices = []
            for line_idx in line_indices:
                try:
                    plot_indices.append(processed_indices_list.index(line_idx))
                except ValueError:
                    print(f"Warning: index {line_idx} from connect_indices is not among the plotted elements. Skipping.")
            return embedding_mds[plot_indices]

        # --- Mode selection ---
        if save_combined_fig:
            print(f"Combining all models and saving to '{combined_fig_name}'...")

            rows = 2
            cols = int(np.ceil(total_models / 2.0))
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.5, rows * 5))
            axes = axes.ravel()

            for idx, model_name in enumerate(self.model_names):
                print(f"  - ({idx + 1}/{total_models}) Plotting model '{model_name}'...")
                
                ax = axes[idx]
                original_embedding = self.Disim_model[idx]

                if element_indices is not None:
                    embedding_to_process = original_embedding[element_indices, :]
                    colors_for_plot = base_colors_np[element_indices]
                else:
                    embedding_to_process = original_embedding
                    colors_for_plot = base_colors_np

                dist_matrix = cdist(embedding_to_process, embedding_to_process, metric='euclidean')
                max_dist = np.max(dist_matrix)
                dissimilarity_matrix = dist_matrix / max_dist if max_dist > 0 else dist_matrix
                mds = MDS(n_components=2, dissimilarity='precomputed', n_init=n_init, random_state=42, n_jobs=-1, verbose=0)
                embedding_mds = mds.fit_transform(dissimilarity_matrix)

                ax.scatter(embedding_mds[:, 0], embedding_mds[:, 1], c=colors_for_plot, s=marker_size, alpha=1.0)
                
                if connect_indices is not None:
                    # [Changed] Decide whether the input is a single list or a list of lists, and always treat it as a list of lists
                    list_of_indices = connect_indices
                    if list_of_indices and not isinstance(list_of_indices[0], list):
                        list_of_indices = [list_of_indices] # Wrap a single list inside a list
                    
                    for index_group in list_of_indices:
                        line_coords = get_line_coords(embedding_mds, element_indices, index_group)
                        if len(line_coords) > 1:
                            closed_loop_coords = np.vstack([line_coords, line_coords[0]])
                            ax.plot(closed_loop_coords[:, 0], closed_loop_coords[:, 1], color='black', linestyle='-')

                if xlim: ax.set_xlim(xlim)
                if ylim: ax.set_ylim(ylim)
                if show_title:
                    fs = title_fontsize if title_fontsize is not None else 10
                    ax.set_title(model_name, fontsize=fs)
                if show_ax_labels:
                    ax.set_xlabel('Dimension 1', fontsize=8)
                    ax.set_ylabel('Dimension 2', fontsize=8)
                if not show_ax_ticks:
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])
                if show_grid: ax.grid(True)
                ax.set_aspect('equal', 'box')

            for i in range(total_models, len(axes)): axes[i].axis('off')
            plt.tight_layout(pad=3.0)
            save_path = os.path.join(save_dir, combined_fig_name)
            fig.savefig(save_path, format='svg', bbox_inches="tight")
            print(f"\nSaved the combined plot to: {save_path}")
            plt.close(fig)

        else: # Individual save mode
            if not save_fig:
                print("\nWarning: because save_fig=False, an interactive window is displayed for each model.")
                print("To continue processing, you must close each displayed window in turn.\n")

            for idx, model_name in enumerate(self.model_names):
                print(f"--- ({idx + 1}/{total_models}) Start processing model '{model_name}' ---")
                
                original_embedding = self.Disim_model[idx]

                if element_indices is not None:
                    embedding_to_process = original_embedding[element_indices, :]
                    colors_for_plot = base_colors_np[element_indices]
                else:
                    embedding_to_process = original_embedding
                    colors_for_plot = base_colors_np

                dist_matrix = cdist(embedding_to_process, embedding_to_process, metric='euclidean')
                max_dist = np.max(dist_matrix)
                dissimilarity_matrix = dist_matrix / max_dist if max_dist > 0 else dist_matrix

                print("  > Running MDS...")
                mds = MDS(n_components=2, dissimilarity='precomputed', n_init=n_init, random_state=42, n_jobs=-1, verbose=0)
                embedding_mds = mds.fit_transform(dissimilarity_matrix)
                print("  > MDS complete.")

                fig, ax = plt.subplots(figsize=(10, 8))
                ax.scatter(embedding_mds[:, 0], embedding_mds[:, 1], c=colors_for_plot, s=marker_size, alpha=1.0)

                if connect_indices is not None:
                    # [Changed] Decide whether the input is a single list or a list of lists, and always treat it as a list of lists
                    list_of_indices = connect_indices
                    if list_of_indices and not isinstance(list_of_indices[0], list):
                        list_of_indices = [list_of_indices] # Wrap a single list inside a list

                    for index_group in list_of_indices:
                        line_coords = get_line_coords(embedding_mds, element_indices, index_group)
                        if len(line_coords) > 1:
                            closed_loop_coords = np.vstack([line_coords, line_coords[0]])
                            ax.plot(closed_loop_coords[:, 0], closed_loop_coords[:, 1], color='black', linestyle='-')

                if xlim: ax.set_xlim(xlim)
                if ylim: ax.set_ylim(ylim)
                if show_title:
                    fs = title_fontsize if title_fontsize is not None else 16
                    ax.set_title(model_name, fontsize=fs, weight='bold')
                if show_ax_labels:
                    ax.set_xlabel('Dimension 1')
                    ax.set_ylabel('Dimension 2')
                if not show_ax_ticks:
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])
                if show_grid: ax.grid(True)
                ax.set_aspect('equal', 'box')

                if save_fig:
                    save_name = f"MDS_2D_{model_name}.svg"
                    save_path = os.path.join(save_dir, save_name)
                    fig.savefig(save_path, format='svg', bbox_inches="tight")
                    print(f"Figure saved to: {save_path}")
                else:
                    plt.show()
                plt.close(fig)

        print("\nFinished plotting all models.")

    def animate_all_models_mds_3d(self, save_fig=False, show_title=False,
                                    show_ax_labels=False, show_ax_ticks=False, xlim=None, ylim=None, zlim=None,
                                    marker_size=50, colors=None, element_indices=None, n_init=4,
                                    elev=30, start_azim=-60, show_grid=True,
                                    duration=12, fps=30, title_fontsize=None):
        """
        Generate a rotating animation of the 3D MDS plot for every loaded model.
        Based on the structure of the animate_all_models_pca function, the computation is done with MDS.

        Args:
            (the arguments of animate_all_models_pca plus arguments specific to MDS)
            n_init (int): Number of MDS initializations (trials).
            element_indices (list): Indices of the elements to be used in MDS.
            show_grid (bool): Whether to show or hide the grid.
            title_fontsize (int): Font size of the title.
        """
        if not self.model_names:
            print("Model data has not been loaded. Please run .load_data() first.")
            return

        total_models = len(self.model_names)
        print(f"Starting 3D MDS animation generation for {total_models} models in total...")

        if not save_fig:
            print("\nWarning: because save_fig=False, an interactive window is displayed for each model.")
            print("To continue processing, you must close each displayed window in turn.\n")

        # --- Preparation ---
        base_colors = colors
        if base_colors is None:
            try:
                color_code_new = np.load(COLOR_ORDER_PATH)
                base_colors = sns.color_palette(color_code_new, n_colors=93)
            except FileNotFoundError:
                print("Warning: Color palette file not found. Using a default palette.")
                base_colors = sns.color_palette("hls", 93)
        
        base_colors_np = np.array(base_colors)
        save_dir = os.path.join(FIGURE_OUTPUT_DIR, "MDS_Animations_3D")
        if save_fig:
            os.makedirs(save_dir, exist_ok=True)

        # --- Loop over all models ---
        for idx, model_name in enumerate(self.model_names):
            print(f"--- ({idx + 1}/{total_models}) Start processing model '{model_name}' ---")
            
            original_embedding = self.Disim_model[idx]

            if element_indices is not None:
                embedding_to_process = original_embedding[element_indices, :]
                colors_for_plot = base_colors_np[element_indices]
            else:
                embedding_to_process = original_embedding
                colors_for_plot = base_colors_np

            dist_matrix = cdist(embedding_to_process, embedding_to_process, metric='euclidean')
            max_dist = np.max(dist_matrix)
            dissimilarity_matrix = dist_matrix / max_dist if max_dist > 0 else dist_matrix

            print("  > Running 3D MDS...")
            mds = MDS(n_components=3, dissimilarity='precomputed', n_init=n_init, random_state=42, n_jobs=-1, verbose=0)
            embedding_mds = mds.fit_transform(dissimilarity_matrix)
            print("  > 3D MDS complete.")

            # --- Animation setup (same as animate_embedding_pca) ---
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(embedding_mds[:, 0], embedding_mds[:, 1], embedding_mds[:, 2], 
                    c=colors_for_plot, s=marker_size, alpha=1.0)

            if show_title:
                fs = title_fontsize if title_fontsize is not None else 16
                ax.set_title(model_name, fontsize=fs, weight='bold')
            if show_ax_labels:
                ax.set_xlabel('Dimension 1')
                ax.set_ylabel('Dimension 2')
                ax.set_zlabel('Dimension 3')
            if not show_ax_ticks:
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                ax.set_zticklabels([])
            if show_grid:
                ax.grid(True)
            if xlim: ax.set_xlim(xlim)
            if ylim: ax.set_ylim(ylim)
            if zlim: ax.set_zlim(zlim)
            
            # --- Create and save the animation (same as animate_embedding_pca) ---
            def update(frame):
                current_azim = start_azim + (360 * frame) / (duration * fps)
                ax.view_init(elev=elev, azim=current_azim)
                return fig,

            ani = FuncAnimation(fig, update, frames=duration * fps, blit=False)

            if save_fig:
                file_title_part = model_name
                save_name = f"Animation_MDS_3D_{file_title_part}.gif"
                save_path = os.path.join(save_dir, save_name)
                
                try:
                    print(f"  > Saving the animation to '{save_path}'...")
                    ani.save(save_path, writer='pillow', fps=fps)
                    print(f"  > Saved the animation to: {save_path}")
                except Exception as e:
                    print(f"\nFailed to save the GIF: {e}")
            else:
                plt.show()

            plt.close(fig)

        print("\nFinished animating all models.")

    def visualize_dissimilarity_matrix(self, 
                                       model_index, 
                                       save_fig=False, 
                                       title=None,
                                       show_title=False, 
                                       show_cbar_label=False, 
                                       show_palette_labels=False,
                                       save_dir=os.path.join(FIGURE_OUTPUT_DIR, "Dissimilarity_Matrix")):
        """
        Draw the dissimilarity matrix of the model at the specified index as a heatmap.
        The visibility of each label can be controlled via arguments.
        """
        # Load the color palette
        color_code_new = np.load(COLOR_ORDER_PATH)
        palette_tsuchiya = sns.color_palette(color_code_new, n_colors=93)

        # Create the save directory
        save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Get the dissimilarity matrix at the specified index
        dissimilarity_matrix = self.model_embeddings[model_index]
        
        # Get the name at the specified index
        title = self.model_names[model_index] if title is None else title
        
        # Draw the heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(dissimilarity_matrix, cmap='viridis', ax=ax, xticklabels=False, yticklabels=False, square=True, 
                    cbar_kws={'pad': 0.02, 'format': '%.1f'})
        
        # 1. Set the figure title (visibility controlled by argument)
        if show_title and title:
            ax.set_title(title, fontsize=30, weight='bold')
        
        # Colorbar settings
        cbar = ax.collections[0].colorbar
        cbar.outline.set_visible(True)
        cbar.outline.set_edgecolor('black')
        cbar.outline.set_linewidth(0.8)
        for label in cbar.ax.get_yticklabels():
            label.set_weight('bold')
        
        # 3. Add a label to the colorbar (visibility controlled by argument)
        if show_cbar_label:
            cbar.set_label("Normalized Euclidean distance", fontsize=24, weight='bold', rotation=270, labelpad=20)
        cbar.ax.tick_params(labelsize=16)


        # Configure the axis spines
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor('black')
            spine.set_linewidth(0.5)

        # Add the color palette to each axis
        palette_axes_x = fig.add_axes([ax.get_position().x0, ax.get_position().y1 - 0.825, ax.get_position().width, 0.045])
        palette_axes_x.imshow([palette_tsuchiya], aspect='auto')
        palette_axes_x.axis('off')

        palette_axes_y = fig.add_axes([ax.get_position().x0 - 0.042, ax.get_position().y0, 0.035, ax.get_position().height])
        palette_axes_y.imshow(np.rot90([palette_tsuchiya], 3), aspect='auto')
        palette_axes_y.axis('off')

        # 2. Add axis labels to the color palette (visibility controlled by argument)
        if show_palette_labels:
            fig.text(0.5, palette_axes_x.get_position().y0 - 0.01, '93 PCCS colors', ha='center', va='top', fontsize=24, weight='bold')
            fig.text(palette_axes_y.get_position().x0 - 0.02, 0.5, '93 PCCS colors', ha='center', va='center', rotation='vertical', fontsize=24, weight='bold')

        # Hide the axis tick labels
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Show the heatmap
        plt.show()

        # Save the heatmap
        if save_fig:
            save_name = f"Dissimilarity_Matrix_of_{title}.svg"
            save_path = os.path.join(save_dir, save_name)
            fig.savefig(save_path, format='svg', bbox_inches="tight")
        plt.close(fig)


    def visualize_best_ot_plan_from_trials(
        self,
        target_index: int,
        reference_index: int = 0,
        save_fig: bool = False,
        title: str = None,
        xlabel: str = None,
        ylabel: str = None,
        show_title: bool = True,
        show_xlabel: bool = True,
        show_ylabel: bool = True,
        show_colorbar_label: bool = True,
        cbar_tick_fontsize: Optional[int] = None  # [New feature] Added argument
    ):
        """
        [Changed] From the results of compute_one_vs_all_parallel_trials, recompute and visualize
        the OT plan of the trial with the minimum GW distance. The size of the four main labels and the colorbar text can be controlled.

        Args:
            (existing arguments omitted)
            show_title (bool): If True, display the main title of the figure.
            show_xlabel (bool): If True, display the label next to the color palette below the X-axis.
            show_ylabel (bool): If True, display the label next to the color palette beside the Y-axis.
            show_colorbar_label (bool): If True, display the colorbar label ("Probability").
            cbar_tick_fontsize (int, optional): Font size of the numeric ticks on the colorbar.
        """
        # --- Preparation and validation (unchanged) ---
        if target_index == reference_index:
            raise ValueError(f"target_index({target_index}) must be different from reference_index({reference_index}).")

        if not (0 <= target_index < self.num_models and 0 <= reference_index < self.num_models):
            raise IndexError(f"Index is out of range for the number of models {self.num_models}.")

        i = min(reference_index, target_index)
        j = max(reference_index, target_index)
        reference_model = self.model_names[i]
        target_model = self.model_names[j]
        key = f"{reference_model}_vs_{target_model}"
        
        result = self.results_dict.get(key)
        if result is None or 'all_gw_distances' not in result:
            print(f"No computation result (all_gw_distances) was found for key '{key}'.")
            return

        # --- Identify the trial with the minimum GW distance (unchanged) ---
        all_distances = result['all_gw_distances']
        min_dist_index = np.argmin(all_distances)
        best_trial_num = min_dist_index + 1
        min_gw_dist = all_distances[min_dist_index]
        
        print(f"Pair '{key}': the minimum GW distance (value: {min_gw_dist:.4f}) occurred at trial #{best_trial_num}.")
        print("Recomputing and visualizing the OT plan for this trial...")

        # --- Recompute the OT plan for the identified trial (unchanged) ---
        C1 = self.model_embeddings[i]
        n = C1.shape[0]
        p = np.ones(n) / n
        C2 = self.model_embeddings[j]
        m = C2.shape[0]
        q = np.ones(m) / m

        np.random.seed(best_trial_num)
        random_C = np.random.rand(n, m)
        epsilon = 1e-1
        random_G = ot.sinkhorn(p, q, random_C, epsilon)
        
        gw, log = ot.gromov.gromov_wasserstein(
            C1, C2, p, q, loss_fun='square_loss', log=True, G0=random_G
        )

        # --- Visualization ---
        color_code_new = np.load(COLOR_ORDER_PATH)
        palette_tsuchiya = sns.color_palette(color_code_new, n_colors=93)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if show_title:
            plot_title = title if title is not None else f'Best OT Plan (Trial #{best_trial_num})\n({reference_model} vs {target_model})'
            ax.set_title(plot_title, fontsize=21, weight='black')
        
        sns.heatmap(gw, cmap='rocket_r', ax=ax, xticklabels=False, yticklabels=False, square=True, cbar_kws={'pad': 0.02})
        
        vmin, vmax = gw.min(), gw.max()
        cbar = ax.collections[0].colorbar
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels([f'{vmin:.1g}', f'{vmax:.3g}'])
        
        # [Changed] Set the style of the colorbar numbers
        for label in cbar.ax.get_yticklabels():
            label.set_fontweight('black')
            if cbar_tick_fontsize is not None:
                label.set_fontsize(cbar_tick_fontsize)

        if show_colorbar_label:
            cbar.ax.set_ylabel("Probability", fontsize=18, weight='black', rotation=270, labelpad=20)
            
        cbar.outline.set_visible(True)
        cbar.outline.set_edgecolor('black')
        cbar.outline.set_linewidth(0.8)
        
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor('black')
            spine.set_linewidth(0.5)

        palette_axes_x = fig.add_axes([ax.get_position().x0, ax.get_position().y1 - 0.825, ax.get_position().width, 0.045])
        palette_axes_x.imshow([palette_tsuchiya], aspect='auto')
        palette_axes_x.axis('off')

        palette_axes_y = fig.add_axes([ax.get_position().x0 - 0.042, ax.get_position().y0, 0.035, ax.get_position().height])
        palette_axes_y.imshow(np.rot90([palette_tsuchiya], 3), aspect='auto')
        palette_axes_y.axis('off')

        ax.set_xticks([])
        ax.set_yticks([])

        if show_xlabel:
            x_label_text = xlabel if xlabel is not None else f'{reference_model}'
            fig.text(0.5, palette_axes_x.get_position().y0 - 0.01, x_label_text, ha='center', va='top', fontsize=18, weight='black')

        if show_ylabel:
            y_label_text = ylabel if ylabel is not None else f'{target_model}'
            fig.text(palette_axes_y.get_position().x0 - 0.02, 0.5, y_label_text, ha='center', va='center', rotation='vertical', fontsize=18, weight='black')

        plt.show()

        # Save logic (unchanged)
        if save_fig:
            save_dir = os.path.join(FIGURE_OUTPUT_DIR, "OT_Plan_from_Trials")
            os.makedirs(save_dir, exist_ok=True)
            key_for_filename = f"{reference_model}_vs_{target_model}"
            save_name = f"Best_OT_Plan_Trial_{best_trial_num}_{key_for_filename}.svg"
            save_path = os.path.join(save_dir, save_name)
            fig.savefig(save_path, format='svg', bbox_inches="tight")
            print(f"Figure saved to: {save_path}")
        
        plt.close(fig)
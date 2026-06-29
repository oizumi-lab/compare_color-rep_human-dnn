#%%
import os
import numpy as np
import pickle

current_dir = os.path.dirname(__file__)
TSUCHIYA_SIM_PATH = os.path.join(current_dir, "../data/Human_Behavior/rearranged_embeddings_list_neutyp_Ngroup=1.npy")
sim_tsuchiya = np.load(TSUCHIYA_SIM_PATH)
hmn_embds = sim_tsuchiya[0]
Dict_Human_Behavior = {
    "Model" : ["Human"],
    "Pretrain_Dataset" : ["Behavior"],
    "Last_Layer_Embeddings" : [hmn_embds]
}

#%% Save and load path using relative path
current_dir = os.path.dirname(__file__)
path = os.path.join(current_dir, '../results/model_dictionaries/Dict_Human_Behavior.pickle')
with open(path, 'wb') as handle:
    pickle.dump(Dict_Human_Behavior, handle, protocol=pickle.HIGHEST_PROTOCOL)
#%% Load the dictionary
with open(path, 'rb') as handle:
    loaded_dict = pickle.load(handle)
    
import os

import h5py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy import stats
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold


def split_and_save_dataset(obj):
    # Read the patient data
    if obj == 'STAD':
        patient = pd.read_csv('preprocess/patids.csv', header=0)
    elif obj == 'CRC':
        patient = pd.read_csv('preprocess/CRC.csv', header=0)

    # Read the image feature data
    path_data = pd.read_csv(f'{obj}image_feature_vectors.csv', header=0)
    # Create the output directory
    output_dir = f'{obj}_csv'
    os.makedirs(output_dir, exist_ok=True)
    # Initialize KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    # Split the data into 5 folds
    for fold, (train_index, test_index) in enumerate(kf.split(patient), 1):
        # Split patient data
        patient_fold = patient.iloc[test_index]

        # Split path data
        path_fold = path_data.iloc[test_index]

        # Save patient data
        patient_fold.to_csv(os.path.join(output_dir, f'{obj}_patient_fold{fold}.csv'), index=False)

        # Save path data
        path_fold.to_csv(os.path.join(output_dir, f'{obj}_path_fold{fold}.csv'), index=False)

        print(f"Fold {fold} saved successfully.")


def read_dataset(model_name,obj):
    if obj == 'STAD':
        patient = pd.read_csv('preprocess/STAD.csv', header=0)
    elif obj=='CRC':
        patient = pd.read_csv('preprocess/CRC.csv', header=0)
    patient_id = patient.iloc[:, 0]
    label = patient.iloc[:, 1]
    omic = patient.iloc[:, 2:]
    omic = np.array(omic, dtype=float)
    label = np.array(label, dtype=float)
    fea_num = omic.shape[1]
    if model_name == 'ProFusMMF_shap':
        path = pd.read_csv(obj+'image_feature_vectors.csv', header=0)
        path = path.iloc[:, 1:]
        path = np.array(path, dtype=float)
        return omic,path,label, patient_id, fea_num
    return omic, label, patient_id, fea_num


def division(model_name,data, path,label, idxs, train_rate, valid_rate):
    data_length = len(data)
    random_indices = np.random.permutation(data_length)
    train_division_index = int(data_length * train_rate)
    valid_division_index = int(data_length * (train_rate + valid_rate))
    train_data = data[random_indices[:train_division_index], :]
    train_label = label[random_indices[:train_division_index]]
    train_idxs = idxs[random_indices[:train_division_index]]
    valid_data = data[random_indices[train_division_index:valid_division_index], :]

    valid_label = label[random_indices[train_division_index:valid_division_index]]
    valid_idxs = idxs[random_indices[train_division_index:valid_division_index]]
    test_data = data[random_indices[valid_division_index:], :]
    test_label = label[random_indices[valid_division_index:]]
    test_idxs = idxs[random_indices[valid_division_index:]]
    train_idxs=list(train_idxs)
    valid_idxs=list(valid_idxs)
    test_idxs=list(test_idxs)
    train_path = path[random_indices[:train_division_index], :]
    valid_path = path[random_indices[train_division_index:valid_division_index], :]
    test_path = path[random_indices[valid_division_index:], :]
    return train_data,train_path, train_label, train_idxs, valid_data,valid_path, valid_label, valid_idxs, test_data, test_path,test_label, test_idxs

def set_seed(seed, flag):
    if flag == True:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

class CreateDataset(Dataset):
    def __init__(self, omic,path, label, idxs, modality, device,obj):
        self.modality = modality
        self.omic = omic
        self.label = label
        self.idxs = idxs
        self.device = device
        self.sta_omic_fea = stats.zscore(omic, axis=0)
        self.path=path
        if obj=='STAD':
            patient = pd.read_csv('preprocess/STAD.csv')
        elif obj=='CRC':
            patient = pd.read_csv('preprocess/CRC.csv')
        self.feature_names = patient.columns[2:].tolist()

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        if self.modality == 'pathomic':
            omic_fea = torch.Tensor(self.sta_omic_fea[idx, :]).to(self.device)
            path_fea=torch.Tensor(self.path[idx,:]).to(self.device)
            label = self.label[idx]
            label = torch.tensor([1 - label, label], dtype=torch.float32, device=self.device)
            return omic_fea,path_fea, label
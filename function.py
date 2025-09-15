import os

import h5py
from PIL import Image
import pandas as pd
import numpy as np

from torchvision import transforms
import torch
from torch.utils.data import Dataset
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from numpy import mean
from scipy import stats


def read_dataset(obj):
    if obj == 'STAD':
        patient = pd.read_csv('preprocess/STAD.csv', header=0)
    elif obj == 'CRC':
        patient = pd.read_csv('preprocess/CRC.csv', header=0)
    patient_id = patient.iloc[:, 0]
    label = patient.iloc[:, 1]
    omic = patient.iloc[:, 2:]
    omic = np.array(omic, dtype=float)
    label = np.array(label, dtype=float)
    fea_num = omic.shape[1]
    return omic, label, patient_id, fea_num


def division(data, label, idxs, train_rate, valid_rate):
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
    return train_data, train_label, train_idxs, valid_data, valid_label, valid_idxs, test_data, test_label, test_idxs


def set_seed(seed, flag):
    if flag == True:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class CreateDataset(Dataset):
    def __init__(self, omic, label, idxs, data_dir, modality, device,obj):
        self.modality = modality
        self.omic = omic
        self.label = label
        self.idxs = idxs
        self.data_dir = data_dir
        self.device = device
        self.sta_omic_fea = stats.zscore(omic, axis=0)
        if obj == 'STAD':
            patient = pd.read_csv('preprocess/STAD.csv')
        elif obj == 'CRC':
            patient = pd.read_csv('preprocess/CRC.csv')
        self.feature_names = patient.columns[2:].tolist()
    def load_images(self, folder_path):
        images = []
        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)
            image = Image.open(file_path)
            image_tensor = transforms.ToTensor()(image)
            images.append(image_tensor)
        return images

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        data_dir = self.data_dir
        if self.modality == 'omic':
            omic_fea = torch.Tensor(self.sta_omic_fea[idx, :]).to(self.device)
            label = self.label[idx]
            label = torch.tensor([1 - label, label], dtype=torch.float32, device=self.device)
            return omic_fea, label


        elif self.modality == 'path':
            case_id = self.idxs[idx]
            label = self.label[idx]
            label = torch.tensor([1 - label, label], dtype=torch.float32, device=self.device)

            subdir_path = os.path.join(data_dir, case_id)
            h5_path = os.path.join(subdir_path, f"{case_id}.h5")

            if os.path.exists(h5_path):
                with h5py.File(h5_path, 'r') as hf:
                    features = torch.from_numpy(hf['features'][:])
                path_features=features.to(self.device)
                return path_features, label
            else:
                print(f"Warning: Cannot find .h5 file for case {case_id}")
                return None,None

        elif self.modality == 'pathomic':
            omic_fea = torch.Tensor(self.sta_omic_fea[idx, :]).to(self.device)
            case_id = self.idxs[idx]
            label = self.label[idx]
            label = torch.tensor([1 - label, label], dtype=torch.float32, device=self.device)

            subdir_path = os.path.join(data_dir, case_id)
            h5_path = os.path.join(subdir_path, f"{case_id}.h5")

            if os.path.exists(h5_path):
                with h5py.File(h5_path, 'r') as hf:
                    features = torch.from_numpy(hf['features'][:])
                path_features = features.to(self.device)
                return omic_fea,path_features, label
            else:
                print(f"Warning: Cannot find .h5 file for case {case_id}")
                return None, None,None


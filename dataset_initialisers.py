from typing import List
import numpy as np
import torch
from torch._C import device
from torch.functional import Tensor
from torch.utils.data import dataloader
from torch.utils.data.dataloader import DataLoader
import constants
from data_analyzer import calculate_relative_entropy, get_image_pixel_value_distribution
from mri_dataset import MRIDataset
from datasources import Datasource
from torch import nn
import json

stacom2019_dev_patients = [*[n for n in range(17, 24)], 44]
stacom2019_test_patients = [*[n for n in range(24, 31)], 56]
stacom2019_train_patients = [
    *[n for n in range(1, 17)], *[n for n in range(31, 44)], *[n for n in range(45, 56)]]


def init_stacom2019_datasets():
    patients: np.ndarray = np.array(
        [n for n in range(1, constants.STACOM2019_PATIENT_COUNT + 1)])

    train_dataset = MRIDataset(Datasource.STACOM2019, stacom2019_train_patients,
                               use_equalization=True, use_normalization=False)
    dev_dataset = MRIDataset(Datasource.STACOM2019, stacom2019_dev_patients,
                             use_augmentation=False, use_equalization=True, use_normalization=False)
    test_dataset = MRIDataset(Datasource.STACOM2019, stacom2019_test_patients,
                              use_augmentation=False, use_equalization=True, use_normalization=False)

    return train_dataset, dev_dataset, test_dataset


def init_whole_miccai2017_dataset():
    return MRIDataset(Datasource.MICCAI2017, patient_numbers=None, use_augmentation=False, use_equalization=True, use_normalization=False)


def init_stacom_miccai_dataset(included_miccai_files_in_train_data_set):
    train_dataset = MRIDataset(Datasource.STACOM2019, patient_numbers=stacom2019_train_patients, use_equalization=True,
                               use_normalization=False, include_files=included_miccai_files_in_train_data_set, use_mixed_data_loader=True)
    dev_dataset = None
    test_dataset = MRIDataset(Datasource.STACOM2019, [*stacom2019_dev_patients, *stacom2019_test_patients], use_augmentation=False,
                              use_equalization=True, use_normalization=False, skip_files=included_miccai_files_in_train_data_set, use_mixed_data_loader=True)
    return train_dataset, dev_dataset, test_dataset


def sort_miccai2017_files_by_loss(model: nn.Module, device: device, skip_files: List[str] = []):
    model.eval()
    dataLoader, _ = get_miccai2017_data_loader_and_dataset(skip_files)
    files = []
    lossfn = nn.MSELoss()
    loss_object_key = "loss"
    for index, data in enumerate(dataLoader):
        bounding_boxes, images, file_names = get_patient_data(device, data)
        with torch.no_grad():
            Y_pred = model(images)
            for i, Y in enumerate(Y_pred):
                loss = lossfn(Y, bounding_boxes[i, :])

                files.append({"file_name": file_names[i], loss_object_key: loss.item()})

    files = sorted(files, key=lambda x: x[loss_object_key], reverse=True)
    return files

def get_patient_data(device, data):
    bounding_boxes = (data["boundingbox"]).to(device)

    images = (data["image"]).to(device)
    file_names = (data["bbox_file_name"])
    return bounding_boxes,images,file_names

def get_miccai2017_data_loader_and_dataset(skip_files, batch_size = 10):
    miccaiDataset = MRIDataset(Datasource.MICCAI2017, patient_numbers=None,
                               use_augmentation=False, use_equalization=True, use_normalization=False, skip_files=skip_files)
    dataLoader = DataLoader(miccaiDataset, batch_size=batch_size, shuffle=False)
    return dataLoader, miccaiDataset

def get_stacom2019_data_loader_and_dataset(batch_size = 10):
    stacomDataset = MRIDataset(Datasource.STACOM2019, patient_numbers=None,
                               use_augmentation=False, use_equalization=True, use_normalization=False)
    dataLoader = DataLoader(stacomDataset, batch_size=batch_size, shuffle=False)
    return dataLoader, stacomDataset

def sort_miccai_files_by_committee(committeeMember1: nn.Module, committeeMember2: nn.Module, device: device, skip_files: List[str] = []):
    committeeMember1.eval()
    committeeMember2.eval()
    dataLoader, _ = get_miccai2017_data_loader_and_dataset(skip_files)
    files = []
    abs_difference_object_key = "abs_sum_of_difference"
    for index, data in enumerate(dataLoader):
         _, images, file_names = get_patient_data(device, data)
         Y_pred1 = committeeMember1(images)
         Y_pred2 = committeeMember2(images)
         for i, Y in enumerate(Y_pred1):
            difference: Tensor = abs(Y - Y_pred2[i, :])
            sum_of_difference = difference.sum().item()
            files.append({"file_name": file_names[i], abs_difference_object_key: sum_of_difference})
    files = sorted(files, key=lambda x: x[abs_difference_object_key], reverse=True)
    return files

def get_distance_matrix_by_relative_entropy(device, skip_files: List[str] = []):
    miccaiDataLoader, miccaiDataset = get_miccai2017_data_loader_and_dataset(skip_files, batch_size=1)
    stacomDataLoader, stacomDataset = get_stacom2019_data_loader_and_dataset(batch_size=1)
    distanceMatrix = np.zeros((len(stacomDataset), len(miccaiDataset)), dtype=np.float32)
    stacomFiles = []
    miccaiFiles = []

    miccaiImageDistributions = []
    for ci, stacomData in enumerate(stacomDataLoader):
        _, stacomImages, stacomFileNames = get_patient_data(device=device, data=stacomData)
        if stacomFileNames[0] not in stacomFiles:
                stacomFiles.append(stacomFileNames[0])
        stacomImage: Tensor = stacomImages[0, :]
        stacomImage = (stacomImage * 255).int()
        stacomDistribution = get_image_pixel_value_distribution(stacomImage)
        print(stacomFileNames)
        for ri, miccaiData in enumerate(miccaiDataLoader):
            _, miccaiImages, miccaiFileNames = get_patient_data(device=device, data=miccaiData)
            if miccaiFileNames[0] not in miccaiFiles:
                miccaiFiles.append(miccaiFileNames[0])
            miccaiImage: Tensor = miccaiImages[0, :]
            miccaiImage = (miccaiImage * 255).int()
            #print(miccaiImage.numpy().shape)
            if len(miccaiImageDistributions) < len(miccaiDataset):
                miccaiDistribution = get_image_pixel_value_distribution(miccaiImage)
                miccaiImageDistributions.append(miccaiDistribution)
            else:
                miccaiDistribution =  miccaiImageDistributions[ri]
            #print(miccaiDistribution)
            relativeEntropy = calculate_relative_entropy(miccaiDistribution, stacomDistribution)
            #print(relativeEntropy)
            distanceMatrix[ci][ri] = relativeEntropy
    return distanceMatrix, stacomFiles, miccaiFiles 


def calculate_and_save_distance_matrix():
    distmatrix, stacomFiles, miccaiFiles = get_distance_matrix_by_relative_entropy("cpu")
    
    print(distmatrix.tolist())
    print(stacomFiles)
    print(miccaiFiles)
    file = open("distanceMatrix.json", "w")
    data = {
        "distanceMatrix": distmatrix.tolist(),
        "stacomFiles": stacomFiles,
        "miccaiFiles": miccaiFiles,
    }
    json.dump(data, file)
    file.close()

#Szia Zsóf
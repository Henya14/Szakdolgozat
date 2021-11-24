from typing import List
import numpy as np
import torch
from torch._C import device
from torch.functional import Tensor
from torch.utils.data import dataloader
from torch.utils.data.dataloader import DataLoader
import constants
from mri_dataset import MRIDataset
from datasources import Datasource
from torch import nn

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
    dataLoader = get_miccai2017_data_loader(skip_files)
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

def get_miccai2017_data_loader(skip_files):
    miccaiDataset = MRIDataset(Datasource.MICCAI2017, patient_numbers=None,
                               use_augmentation=False, use_equalization=True, use_normalization=False, skip_files=skip_files)
    dataLoader = DataLoader(miccaiDataset, batch_size=10, shuffle=False)
    return dataLoader

def sort_miccai_files_by_committee(committeeMember1: nn.Module, committeeMember2: nn.Module, device: device, skip_files: List[str] = []):
    committeeMember1.eval()
    committeeMember2.eval()
    dataLoader = get_miccai2017_data_loader(skip_files)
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
from typing import List
import numpy as np
import torch
from torch._C import device
from torch.functional import Tensor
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
    train_dataset = MRIDataset(Datasource.STACOM2019, stacom2019_train_patients, use_equalization=True,
                               use_normalization=False, include_files=included_miccai_files_in_train_data_set, use_mixed_data_loader=True, add_stacom2019_files=False)
    dev_dataset = None
    test_dataset = MRIDataset(Datasource.STACOM2019, [*stacom2019_dev_patients, *stacom2019_test_patients], use_augmentation=False,
                              use_equalization=True, use_normalization=False, skip_files=included_miccai_files_in_train_data_set, use_mixed_data_loader=True)
    return train_dataset, dev_dataset, test_dataset


def sort_miccai2017_files_by_loss(model: nn.Module, device: device, skip_files: List[str] = []):
    model.eval()
    miccaiDataset = MRIDataset(Datasource.MICCAI2017, patient_numbers=None,
                               use_augmentation=False, use_equalization=True, use_normalization=False, skip_files=skip_files)
    files = []
    lossfn = nn.MSELoss()
    dataLoader = DataLoader(miccaiDataset, batch_size=10, shuffle=False)
    for index, data in enumerate(dataLoader):
        bounding_boxes = (data["boundingbox"]).to(device)

        images = (data["image"]).to(device)
        file_names = (data["bbox_file_name"])
        with torch.no_grad():
            Y_pred = model(images)
            for i, Y in enumerate(Y_pred):
                loss = lossfn(Y, bounding_boxes[i, :])

                files.append({"file_name": file_names[i], "loss": loss.item()})

    files = sorted(files, key=lambda x: x["loss"], reverse=True)
    return files

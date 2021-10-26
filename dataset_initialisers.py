import numpy as np
import constants
from mri_dataset import MRIDataset
from datasources import Datasource

def init_stacom2019_datasets():
    patients: np.ndarray = np.array(
        [n for n in range(1, constants.STACOM2019_PATIENT_COUNT + 1)])
    dev_patients = [*[n for n in range(17, 24)], 44]
    test_patients = [*[n for n in range(24, 31)], 56]
    train_patients = [*[n for n in range(1, 17)], *[n for n in range(31, 44)], *[n for n in range(45, 56)]]

    train_dataset = MRIDataset(Datasource.STACOM2019, train_patients, use_equalization=True, use_normalization=False)
    dev_dataset = MRIDataset(Datasource.STACOM2019, dev_patients, use_augmentation=False, use_equalization=True, use_normalization=False)
    test_dataset = MRIDataset(Datasource.STACOM2019, test_patients, use_augmentation=False, use_equalization=True, use_normalization=False)

    return train_dataset, dev_dataset, test_dataset


def init_Miccai2017_cross_validation_dataset():
    return MRIDataset(Datasource.MICCAI2017, patient_numbers=None, use_augmentation=False, use_equalization=True, use_normalization=False)
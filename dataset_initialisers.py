import numpy as np
import constants
from mri_dataset import MRIDataset
from datasources import Datasource

def init_stacom2019_datasets():
    patients: np.ndarray = np.array(
        [n for n in range(1, constants.STACOM2019_PATIENT_COUNT + 1)])
    train_patients = [n for n in range(1, 41)]
    dev_patients = [n for n in range(41, 49)]
    test_patients = [n for n in range(49, constants.STACOM2019_PATIENT_COUNT + 1)]

    train_dataset = MRIDataset(Datasource.STACOM2019, train_patients, use_equalization=False)
    dev_dataset = MRIDataset(Datasource.STACOM2019, dev_patients, use_augmentation=False, use_equalization=False)
    test_dataset = MRIDataset(Datasource.STACOM2019, test_patients, use_augmentation=False, use_equalization=False)

    return train_dataset, dev_dataset, test_dataset

import numpy as np
import Constants
from MRIDataset import MRIDataset
from Datasources import Datasource

def init_stacom2019_datasets():
    patients: np.ndarray = np.array(
        [n for n in range(1, Constants.STACOM2019_PATIENT_COUNT + 1)])
    train_patients = np.random.choice(patients, size=40, replace=False)
    patients_minus_train_patients = np.setdiff1d(patients, train_patients)
    dev_patients = np.random.choice(
        patients_minus_train_patients, size=8, replace=False)
    test_patients = np.setdiff1d(patients_minus_train_patients, dev_patients)

    train_dataset = MRIDataset(Datasource.STACOM2019, train_patients)
    dev_dataset = MRIDataset(Datasource.STACOM2019, dev_patients)
    test_dataset = MRIDataset(Datasource.STACOM2019, test_patients)

    return train_dataset, dev_dataset, test_dataset

from typing import List
import albumentations as alb
from numpy.core.fromnumeric import std
from torch.utils.data import Dataset
from datasources import Datasource
import constants
import os
import numpy as np
import json
from bounding_box_converters import convert_bbox_to_coco, convert_coco_to_yolo
import torch
import normalisers


class MRIDataset(Dataset):
    def __init__(self, type: Datasource, patient_numbers: np.ndarray = None, use_augmentation: bool = True, use_normalization: bool = True, use_equalization: bool = True, include_files: List[str] = None, skip_files: List[str] = [], use_mixed_data_loader = False, add_stacom2019_files = True):
        self.type = type
        self.data_directory = constants.STACOM2019_DATA_DIRECTORY if self.type == Datasource.STACOM2019 else constants.MICCAI2017_DATA_DIRECTORY
        (self.patient_data, self.bbox_file_names) = self.load_stacom_and_selected_miccai_files(stacom_patient_numbers=patient_numbers, include_miccai_files=include_files, skip_files=skip_files, add_stacom2019_files=add_stacom2019_files) if use_mixed_data_loader else self.load_patient_data(
            patient_numbers, include_files=include_files, skip_files=skip_files) 
            
        self.use_normalization = use_normalization
        self.use_equalization = use_equalization
        augmentations = [alb.RandomRotate90(),
                         alb.RandomScale(),
                         alb.VerticalFlip(),
                         alb.RandomSizedBBoxSafeCrop(constants.NN_IMAGE_INPUT_SIZE,
                                                     constants.NN_IMAGE_INPUT_SIZE, p=0.9)] if use_augmentation else []
        bbox_params = alb.BboxParams(
            format="coco", label_fields=[], min_visibility=0.7)
        self.transform = alb.Compose([
            *augmentations,
            alb.Resize(constants.NN_IMAGE_INPUT_SIZE,
                       constants.NN_IMAGE_INPUT_SIZE),

        ], bbox_params=bbox_params)

        # Separate equalization, so it is not executed multiple times in the transformation loop
        equalizations = [alb.Equalize(
            always_apply=True)] if use_equalization else []
        self.equalization = alb.Compose([
            *equalizations,
        ], bbox_params=bbox_params)

    def load_stacom_and_selected_miccai_files(self, stacom_patient_numbers, include_miccai_files, skip_files, add_stacom2019_files = True):
        stacom2019_bbox_files = []
        if add_stacom2019_files:
            stacom2019_bbox_files = self.get_bbox_files(
                constants.STACOM2019_DATA_DIRECTORY, skip_files=skip_files)
            stacom2019_bbox_files = self.get_files_for_patients(
                stacom_patient_numbers, stacom2019_bbox_files)
        
        miccai2017_bbox_files = self.get_bbox_files(
            constants.MICCAI2017_DATA_DIRECTORY, include_files=include_miccai_files, skip_files=skip_files)
        (stacom2019_patient_data, stacom2019_bbox_file_names_data) = self.get_patient_data(stacom2019_bbox_files, constants.STACOM2019_DATA_DIRECTORY)
        (miccai2017_patient_data, miccai2017_bbox_file_names_data) = self.get_patient_data(miccai2017_bbox_files, constants.MICCAI2017_DATA_DIRECTORY)
        
        return ([*stacom2019_patient_data, *miccai2017_patient_data], [*stacom2019_bbox_file_names_data, *miccai2017_bbox_file_names_data])

    def load_patient_data(self, patient_numbers: np.ndarray, include_files: List[str] = None, skip_files: List[str] = []) -> np.ndarray:
        bounding_box_files = self.get_bbox_files(
            self.data_directory, include_files=include_files, skip_files=skip_files)

        bounding_box_files = self.get_files_for_patients(
            patient_numbers, bounding_box_files)
        return self.get_patient_data(bounding_box_files, self.data_directory)

    def get_bbox_files(self, data_directory, include_files: List[str] = None, skip_files: List[str] = []):
        bounding_box_files = [f for f in os.listdir(data_directory) if os.path.isfile(
            os.path.join(data_directory, f)) if f.find("boundingbox") != -1 if f not in skip_files]
        if include_files:
            bounding_box_files = [
                f for f in bounding_box_files if f in include_files]
        return bounding_box_files

    def get_files_for_patients(self, patient_numbers, bounding_box_files):
        files = list(filter(lambda f: self.get_patient_number_from_file_name(
            f) in patient_numbers, bounding_box_files)) if patient_numbers else bounding_box_files
        return files

    def get_patient_data(self, bounding_box_files, data_directory):
        patient_data = []
        bbox_file_names = []
        for bf in bounding_box_files:
            file = open(os.path.join(data_directory, bf), "r")
            data = json.load(file)
            patient_data.append(data)
            bbox_file_names.append(bf)
            file.close()
        return (patient_data, bbox_file_names)

    def __len__(self):
        return len(self.patient_data)

    def __getitem__(self, index):
        boundingbox = self.patient_data[index]
        bbox_file_name = self.bbox_file_names[index]
        image_location = os.path.join(
            *boundingbox["image_location"].split("\\"))
        image_file = open(image_location, "r")
        image = np.array(json.load(image_file))
        image = np.uint8((image / image.max()) * 255)
        image_file.close()

        coco_bboxes = [convert_bbox_to_coco(boundingbox)]
        transform_result: np.array = self.transform(
            image=image, bboxes=coco_bboxes)
        while len(transform_result["bboxes"]) < 1:
            transform_result = self.transform(image=image, bboxes=coco_bboxes)
        if self.use_equalization:
            transform_result: np.array = self.equalization(
                image=transform_result["image"], bboxes=transform_result["bboxes"])
        bbox = transform_result["bboxes"][0]
        bbox = convert_coco_to_yolo(bbox)
        image = torch.from_numpy(transform_result["image"]).float() / 255
        image = image.reshape(
            (-1, constants.NN_IMAGE_INPUT_SIZE, constants.NN_IMAGE_INPUT_SIZE))
        boundingbox = normalisers.normalize_bbox(torch.tensor(
            bbox).float()) if self.use_normalization else torch.tensor(bbox).float()

        return {"boundingbox": boundingbox, "image": image, "bbox_file_name": bbox_file_name}

    def get_patient_number_from_file_name(self, file_name: str) -> int:
        return int((file_name.split("_")[0]).split("patient")[1])

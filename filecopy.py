import shutil
import os
from os.path import isfile, isdir
import json
import numpy as np
import matplotlib as plt




#MICCAI2017_WORKING_DIRECTORY = 'D:\\Szakdolgozat\\Data\\miccai2017\\training\\'
MICCAI2017_WORKING_DIRECTORY = 'Data\\done_data2\\miccai2017\\'
STACOM2019_WORKING_DIRECTORY = 'Data\\done_data2\\stacom2019\\'


def copy_to_done_data() :
    miccai2017_folders = [f for f in os.listdir(MICCAI2017_WORKING_DIRECTORY) if isdir(os.path.join(MICCAI2017_WORKING_DIRECTORY, f))]
    files = []

    for folder in miccai2017_folders:
        files.extend([os.path.join(MICCAI2017_WORKING_DIRECTORY, folder, f) for f in os.listdir(os.path.join(MICCAI2017_WORKING_DIRECTORY,folder)) if isfile(os.path.join(MICCAI2017_WORKING_DIRECTORY, folder, f)) if f.find(".json") != -1])
    for file in files:
        shutil.copy(file, 'D:\\Szakdolgozat\\Data\\done_data2\\')
    print(files)

def change_image_path():
    for file in [f for f in os.listdir(STACOM2019_WORKING_DIRECTORY) if isfile(os.path.join(STACOM2019_WORKING_DIRECTORY, f)) if f.find("image") == -1]:
        print(file)
        f = open(os.path.join(STACOM2019_WORKING_DIRECTORY, file), "r")
        data = json.load(f)
        data["image_location"] = os.path.join(STACOM2019_WORKING_DIRECTORY, file.replace("boundingbox", "image"))
        print(data)
        f.close()
        f = open(os.path.join(STACOM2019_WORKING_DIRECTORY, file), "w")
        f.write(json.dumps(data))
        f.close()
change_image_path()
def map_miccai_filename(filename, files):
    [name, extension] = filename.split(".")
    [patient, original_frame_name, generated_frame_name] = name.split("_")


def three_zero_format_number(number):
    zeros = ""
    if number < 10:
        zeros = "00"
    elif number < 100:
        zeros = "0" 
    return f'{zeros}{number}'

def get_patient_name(index):
   
    return f'patient{three_zero_format_number(index)}'
def split_image_from_bounding_box_miccai():
    DESTINATION_DIRECTORY = 'D:\\Szakdolgozat\\Data\\done_data2\\miccai2017'
    miccai_files = [f for f in os.listdir(MICCAI2017_WORKING_DIRECTORY) if isfile(os.path.join(MICCAI2017_WORKING_DIRECTORY, f))]
    last_patient_index = int(((miccai_files[len(miccai_files) - 1].split(".")[0]).split("_")[0]).split("patient")[1])

    for i in range(1, last_patient_index + 1):
        filtered_files = list(filter(lambda f: f.find(get_patient_name(i)) != -1, miccai_files))
        for j in range(len(filtered_files)):
            file = open(os.path.join(MICCAI2017_WORKING_DIRECTORY, filtered_files[j]), "r")
            bounding_box = json.load(file)
            image = bounding_box["image"]

            new_bounding_box = {}
            new_bounding_box["p0"] = bounding_box["p0"]
            new_bounding_box["width"] = bounding_box["width"]
            new_bounding_box["height"] = bounding_box["height"]
            [name, extension] = filtered_files[j].split(".")
            [patient, _, _] = filtered_files[j].split("_")

            new_file_name_common_part = f'{patient}_frame{three_zero_format_number(j + 1)}.miccai2017'
            new_bounding_box["image_location"] = os.path.join(DESTINATION_DIRECTORY, f'{new_file_name_common_part}.image.json')
            new_bounding_box_file_name = os.path.join(DESTINATION_DIRECTORY, f'{new_file_name_common_part}.boundingbox.json')
            
            bounding_box_json_data = json.dumps(new_bounding_box)
            f = open(new_bounding_box_file_name, "w")
            f.write(bounding_box_json_data)
            f.close()
            image_json_data = json.dumps(image)
            f = open(new_bounding_box["image_location"], "w")
            f.write(image_json_data)
            f.close()

def split_image_from_bounding_box_stacom2019():
    DESTINATION_DIRECTORY = 'D:\\Szakdolgozat\\Data\\done_data2\\stacom2019'
    files = [f for f in os.listdir(STACOM2019_WORKING_DIRECTORY) if isfile(os.path.join(STACOM2019_WORKING_DIRECTORY, f))]
    last_patient_index = 56
    for i in range(1, last_patient_index + 1):
        filtered_files = list(filter(lambda f : f.find(f'patient{i}') != -1, files))
        for j in range(len(filtered_files)):
            file = open(os.path.join(STACOM2019_WORKING_DIRECTORY, filtered_files[j]), "r")
            bounding_box = json.load(file)
            image = bounding_box["image"]

            new_bounding_box = {}
            new_bounding_box["p0"] = bounding_box["p0"]
            new_bounding_box["width"] = bounding_box["width"]
            new_bounding_box["height"] = bounding_box["height"]
            [name, extension] = filtered_files[j].split(".")
            [patient, frame] = name.split("_")
            [_, patient_number] = patient.split("patient")
            new_file_name_common_part = f'{get_patient_name(int(patient_number))}_{frame}.stacom2019'
            new_bounding_box["image_location"] = os.path.join(DESTINATION_DIRECTORY, f'{new_file_name_common_part}.image.json')
            new_bounding_box_file_name = os.path.join(DESTINATION_DIRECTORY, f'{new_file_name_common_part}.boundingbox.json')

            bounding_box_json_data = json.dumps(new_bounding_box)
            f = open(new_bounding_box_file_name, "w")
            f.write(bounding_box_json_data)
            f.close()
            image_json_data = json.dumps(image)
            f = open(new_bounding_box["image_location"], "w")
            f.write(image_json_data)
            f.close()

#split_image_from_bounding_box_miccai()
#split_image_from_bounding_box_stacom2019()


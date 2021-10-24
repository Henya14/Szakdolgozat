import torch
from matplotlib import pyplot as plt

from torch.utils.data.dataloader import DataLoader
from bounding_box_converters import convert_bbox_to_pascal, convert_coco_to_pascal, convert_coco_to_yolo, convert_yolo_to_coco, convert_yolo_to_pascal
import constants
from datasources import Datasource
import numpy as np

from mri_dataset import MRIDataset
import normalisers


def plot_pascal_bounding_box_point_distribution(data_loader):
    upper_left_x_coords = []
    upper_left_y_coords = []
    lower_right_x_coords = []
    lower_right_y_coords = []
    for mini_batch_num, data in enumerate(data_loader):
        [x1, y1, x2, y2] = convert_yolo_to_pascal(data["boundingbox"][0])
        upper_left_x_coords.append(x1.item())
        upper_left_y_coords.append(y1.item())
        lower_right_x_coords.append(x2.item())
        lower_right_y_coords.append(y2.item())
            
    plt.xlim((0, constants.NN_IMAGE_INPUT_SIZE))
    plt.xlabel("X (pixel)")
    plt.ylim((constants.NN_IMAGE_INPUT_SIZE, 0))
    plt.ylabel("Y (pixel)")
    plt.scatter(upper_left_x_coords, upper_left_y_coords, c='C0', label="Balfelső pontok", alpha=0.5)
    plt.scatter(lower_right_x_coords, lower_right_y_coords, c='C1', label="Jobb alsó pontok", alpha=0.5)

    plt.legend()
    plt.show()
    plt.close()

def plot_coco_yolo_bounding_box_distributions(data_loader, should_convert_to_coco: bool = False):
    x_coords = []
    y_coords = []
    widths = []
    heights = []
    for mini_batch_num, data in enumerate(data_loader):
        bbox = data["boundingbox"][0]
        bbox = bbox
        bbox = convert_yolo_to_coco(bbox) if should_convert_to_coco else bbox
        [x, y, width, height] = bbox
        x_coords.append(x.item())
        y_coords.append(y.item())
        widths.append(width.item())
        heights.append(height.item())
    
    plt.xlim((0, constants.NN_IMAGE_INPUT_SIZE))
    plt.xlabel("X (pixel)")
    plt.ylim((constants.NN_IMAGE_INPUT_SIZE, 0))
    plt.ylabel("Y (pixel)")
    plt.scatter(x_coords, y_coords, label="Pontok elhelyezkedése", alpha=0.5)
    plt.legend()
    plt.show()
    plt.close()

    
    plot_hist(widths, "Hossz (pixel)", (0, constants.NN_IMAGE_INPUT_SIZE), (0,300))
    plot_hist(heights, "Magasság (pixel)", (0, constants.NN_IMAGE_INPUT_SIZE), (0,300))
    


def plot_hist(data, label, xlim, ylim = None):
    plt.xlabel(label)
    plt.ylabel("Darab")
    plt.xlim(xlim)
    if ylim:
        plt.ylim(ylim)
    plt.hist(data, density=False, bins=20, color="C1")
    #plt.plot(widths, heights, alpha=0.7)
    plt.show()
    plt.close()

dataset = MRIDataset(Datasource.MICCAI2017, use_augmentation=False, use_normalization=False, use_equalization=False)
data_loader = DataLoader(dataset, batch_size=1)

plot_pascal_bounding_box_point_distribution(data_loader=data_loader)
plot_coco_yolo_bounding_box_distributions(data_loader=data_loader)
plot_coco_yolo_bounding_box_distributions(data_loader=data_loader, should_convert_to_coco=True)

def plot_image_pixel_distribution(data_loader):
    pixel_means = []
    for _, data in enumerate(data_loader):
        image: torch.Tensor = (data["image"])[0, : ] 
        mean = image.mean().item()
        pixel_means.append(mean)
    plt.xlim(0, 1)
    plot_hist(pixel_means, "Átlagos pixel érték", (0,1), (0, 1200))

plot_image_pixel_distribution(data_loader)
train_patients = [n for n in range(1, 41)]
dev_patients = [n for n in range(41, 49)]
train_data_loader = DataLoader(MRIDataset(Datasource.STACOM2019, patient_numbers=train_patients, use_equalization=False))
dev_data_loader = DataLoader(MRIDataset(Datasource.STACOM2019, patient_numbers=dev_patients, use_augmentation=False, use_equalization=False))

plot_image_pixel_distribution(train_data_loader)
#plot_coco_yolo_bounding_box_distributions(data_loader=train_data_loader, should_convert_to_coco=False)
plot_image_pixel_distribution(dev_data_loader)
#plot_coco_yolo_bounding_box_distributions(data_loader=dev_data_loader, should_convert_to_coco=False)
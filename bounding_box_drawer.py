import tkinter
import constants
from tkinter.constants import BOTH, COMMAND, INSERT
from typing import Text
from genericpath import isdir
import os
from os.path import isfile, isdir
import scipy.io
from matplotlib import image, pyplot as plt, patches
import numpy as np
import json
from datasources import Datasource
import copy
from tkinter import Button, Label, Tk, Canvas, Frame
from PIL import ImageTk, Image
import albumentations as alb
#from nilearn import image


MAT_FILE_FILE_EXTENSION = "mat"
BOUNDING_BOX_FILE_EXTENSION = "json"

STACOM2019_WORKING_DIRECTORY = 'E:\\Szakdolgozat\\Program\\Data\\Data\\stacom2019\\TrainingData_LVQuan19\\'
MICCAI2017_WORKING_DIRECTORY = 'E:\\Szakdolgozat\\Program\\Data\\Data\\miccai2017\\training\\'

#miccai2017_folders = [f for f in os.listdir(MICCAI2017_WORKING_DIRECTORY) if isdir(os.path.join(MICCAI2017_WORKING_DIRECTORY, f))]
#stacom2019_files = [f for f in os.listdir(STACOM2019_WORKING_DIRECTORY) if isfile(os.path.join(STACOM2019_WORKING_DIRECTORY, f))]


#mat_files = list(filter(lambda f: f.split('.')[1] == MAT_FILE_FILE_EXTENSION ,stacom2019_files))
#bounding_box_files = list(filter(lambda f: f.split('.')[1] == BOUNDING_BOX_FILE_EXTENSION ,stacom2019_files))

#stacom2019_files = [f for f in os.listdir(os.path.join("Data", "done_data2", "stacom2019")) if isfile(os.path.join("Data", "done_data2", "stacom2019", f))]
#
#stacom2019_files = list(filter(lambda f: f.find("patient001") != -1 and f.find("image") != -1, stacom2019_files))
#
#images = []
#for image_file in stacom2019_files:
#    file = open(os.path.join("Data", "done_data2", "stacom2019", image_file))
#    img = json.load(file)
#    images.append(img)
#    file.close()
#display_all_images([], np.array(images))

def display_all_images(bounding_box, images):
    number_of_images = images.shape[0]
    rows = int(number_of_images / 4)
    cols = int(number_of_images / (rows)) + 1
    print(cols, rows)
    fig = plt.figure(figsize=(rows, cols))
    for i in range(images.shape[0]):
        ax = fig.add_subplot(rows, cols, i + 1)
        plt.imshow(images[i, :, :], interpolation='nearest')
        #ax.add_patch(patches.Rectangle(
        #    bounding_box["p0"], width=bounding_box["width"], height=bounding_box["height"], edgecolor="r", facecolor='none'))
        plt.draw()
    plt.show()


def display_bounding_box(bounding_box, image):
    fig, ax = plt.subplots()
    ax.imshow(image, interpolation='nearest')
    ax.add_patch(patches.Rectangle(bounding_box["p0"], width=bounding_box["width"],
                 height=bounding_box["height"], edgecolor="r", facecolor='none'))
    plt.show()


def save_data(bounding_box, data_file_name):
    save_data = copy.deepcopy(bounding_box)
    save_data["image"] = bounding_box["image"].tolist()
    json_data = json.dumps(save_data)
    f = open(data_file_name, "w")
    f.write(json_data)
    f.close()


def load_data(bounding_box_file_name):
    f = open(bounding_box_file_name, "r")
    bounding_box = json.load(f)

    if("image" in bounding_box):
        bounding_box["image"] = np.array(
            bounding_box["image"], dtype=np.float32)
    f.close()
    return bounding_box


def get_bounding_box(choice, bounding_box):
    p0 = (int(choice[0]), int(choice[1]))
    width = int(choice[2])
    height = int(choice[3])
    prev_bounding_box = f'({choice[0]}, {choice[1]}) w: {choice[2]}, h: {choice[3]}'
    bounding_box["p0"] = p0
    bounding_box["width"] = width
    bounding_box["height"] = height
    return (bounding_box, prev_bounding_box)


def get_bouding_box_file_name(file_name, image_index):
    print(file_name)
    image_index = image_index + 1
    print(image_index)
    bounding_box_file_name = os.path.join("" if type == Datasource.MICCAI2017 else STACOM2019_WORKING_DIRECTORY, file_name + "_frame" + (
        "0" if image_index >= 10 else "00") + str(image_index)) + "." + BOUNDING_BOX_FILE_EXTENSION
    print(bounding_box_file_name)
    return bounding_box_file_name


def load_images(type, file):
    if(type == Datasource.STACOM2019):
        return np.array(scipy.io.loadmat(STACOM2019_WORKING_DIRECTORY + file)["image"])
    elif(type == Datasource.MICCAI2017):
        return image.load_img(file).get_data()


def display_file_images(file, type, canvas):
    [file_name, *rest] = file.split('.')
    image_index = 0
    images = load_images(file=file, type=type)

    bounding_box, bounding_box_file_name, is_bounding_box_saved = init_bounding_box(
        file_name, image_index)


def display_console_options(file, type):

    [file_name, *rest] = file.split('.')
    image_index = 0
    images = load_images(file=file, type=type)

    bounding_box, bounding_box_file_name, is_bounding_box_saved = init_bounding_box(
        file_name, image_index)

    display_bounding_box(bounding_box, bounding_box["image"])
    prev_bounding_box = ""
    while(True):
        print("File: " + file)
        print("Image index: " + str(image_index))
        print("All images: " + str(images.shape[-1]))
        choice = input("D - Display result\n"
                       "S - Save result\n"
                       "N - Next patient\n"
                       "I - Next image\n"
                       "X - Exit\n"
                       "x, y, width, height:" + prev_bounding_box+"\n")

        choice = choice.split(" ")
        if len(choice) == 4:
            bounding_box, prev_bounding_box = get_bounding_box(
                choice, bounding_box)
            display_bounding_box(bounding_box, bounding_box["image"])
        else:
            char = choice[0]
            if char.upper() == "A":
                display_all_images(bounding_box, images)
#                for i in range(images.shape[-1]):
#                    display_bounding_box(bounding_box, images, i)
            elif char.upper() == "S":
                save_data(bounding_box, bounding_box_file_name)
                is_bounding_box_saved = True
                print("Bounding box saved")
            elif char.upper() == "N":
                if not is_bounding_box_saved:
                    print("Bounding box not saved!!")
                elif is_bounding_box_saved and image_index + 1 >= images.shape[-1]:
                    return True
                else:
                    image_index = image_index + 1
                    bounding_box, bounding_box_file_name, is_bounding_box_saved = init_bounding_box(
                        file_name, image_index)
                    display_bounding_box(bounding_box, bounding_box["image"])
            elif char.upper() == "D":
                display_bounding_box(bounding_box, bounding_box["image"])
            elif char.upper() == "X":
                quit()
            else:
                print("invalid character")
            print(char)


def init_bounding_box(file_name, working_directory, bounding_box={
    "p0": (0, 0),
    "width": 0,
    "height": 0
}):
   # bounding_box = {
    #    "p0": (0, 0),
    #    "width": 0,
    #    "height": 0
    # }

    is_bounding_box_saved = False

    #bounding_box_file_name = get_bouding_box_file_name(file_name=file_name, image_index=0)
    #bounding_box["image"] = images[:,:,image_index]
    if os.path.exists(os.path.join(working_directory, file_name)):
        file = open(os.path.join(os.path.join(
            working_directory, file_name)), "r")
        data = json.load(file)
        bounding_box = data
        is_bounding_box_saved = True
    return bounding_box, file_name, is_bounding_box_saved


def run_simple_bounding_box_drawer(DataSource, MICCAI2017_WORKING_DIRECTORY, miccai2017_folders, mat_files, display_console_options):
    data_source = input("Choose a data source\n"
                        "M - Miccai2017\n"
                        "S - Stacom2019\n")
    found_26 = False
    if data_source[0].upper() == 'M':
        for folder in miccai2017_folders:
            miccai_data = DCMreaderMC7(MICCAI2017_WORKING_DIRECTORY + folder)
            for value in miccai_data.get_imagepaths().values():
                file = value["path"]
#            if(file.find("079") == -1 and not found_26):
#                continue
#            else:
#                found_26 = True
                if display_console_options(file, DataSource.MICCAI2017):
                    continue
    elif data_source[0].upper() == 'S':
        for file in mat_files:
            if(file.find("16") == -1 and not found_26):
                continue
            else:
                found_26 = True
            if display_console_options(file, DataSource.STACOM2019):
                continue

#run_simple_bounding_box_drawer(DataSource, MICCAI2017_WORKING_DIRECTORY, miccai2017_folders, mat_files, display_console_options)


class BoundingBoxDrawer(Frame):
    def __init__(self, data_type):
        self.data_type = data_type
        self.folder_index = 0
        self.file_index = 0
        self.draw_image = None
        self.is_dragging = False
        self.is_dragging_left = False
        self.is_dragging_right = False
        self.is_dragging_top = False
        self.is_dragging_bottom = False

        super().__init__()
        self.initUI()

    def initUI(self):
        self.rect = None
        self.master.title("Awesome Bounding Box Drawer")
        self.pack(fill=BOTH, expand=1)

        self.text = tkinter.StringVar()
        self.is_bounding_box_saved = tkinter.BooleanVar()
        self.text.set("saved:" + str(self.is_bounding_box_saved.get()))
        self.canvas = Canvas(self)
        self.canvas.pack(fill=BOTH, expand=1)
        self.canvas.bind("<Button-1>", self.mouse_clicked)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_released)
        self.canvas.bind("<B1-Motion>", self.mouse_motion)
        self.canvas.bind_all("<space>", lambda event: self.save_and_next())
        #self.canvas.bind_all("<p>", lambda event: self.previous_image())
        self.canvas.bind_all("<u>", lambda event: self.load_next_file())
        #self.canvas.bind_all("<n>", lambda event: self.next_image())
        #self.canvas.bind_all("<r>", lambda event: self.remove_image())

        save_and_next = Button(
            self, text="Save&Next (Space)", command=self.save_and_next)
        save_and_next.pack(side=tkinter.LEFT)

        save_button = Button(self, text="Save", command=self.save_bounding_box)
        save_button.pack(side=tkinter.LEFT)

        remove_button = Button(self, text="Remove", command=self.remove_image)
        remove_button.pack(side=tkinter.LEFT)

        #next_button = Button(self, text="Next (N)", command=self.next_image)
        # next_button.pack(side=tkinter.LEFT)

        #prev_button = Button(self, text="Prev (P)", command=self.previous_image)
        # prev_button.pack(side=tkinter.LEFT)

        skip_button = Button(self, text="Next (U)",
                             command=self.load_next_file)
        skip_button.pack(side=tkinter.LEFT)

        saved_label = Label(self, text="saved")
        saved_label.pack(side=tkinter.LEFT)

        saved_boolean = Label(self, textvariable=self.is_bounding_box_saved)
        saved_boolean.pack(side=tkinter.LEFT)

        file_label = Label(self, text="File")
        file_label.pack(side=tkinter.LEFT)

        self.file_variable = tkinter.StringVar()
        self.file_variable.set("")
        file_name = Label(self, textvariable=self.file_variable)
        file_name.pack(side=tkinter.LEFT)

        self.image_index = tkinter.IntVar()
        self.image_index.set(0)
        image_index_label = Label(self, textvariable=self.image_index)
        image_index_label.pack(side=tkinter.LEFT)

        self.init_files()

    def init_files(self):
        self.data_directory = constants.STACOM2019_DATA_DIRECTORY if self.data_type == Datasource.STACOM2019 else constants.MICCAI2017_DATA_DIRECTORY
        self.files = [f for f in os.listdir(self.data_directory) if os.path.isfile(
            os.path.join(self.data_directory, f)) if f.find("boundingbox") != -1]

        self.file = self.files[0]
        self.file_name = self.file.split(".")[0]
        self.load_image(self.file, self.data_type)
        self.init_bounding_box()

    def skip_all_images(self):
        self.load_next_file()

    def save_and_next(self):
        self.save_bounding_box()
        self.load_next_file()

    def draw_MRI_image(self):
        self.canvas.delete(self.draw_image)
        print(self.image.shape)
        transform = alb.Compose([alb.Equalize(always_apply=True)])
        self.PIL_image = ImageTk.PhotoImage(
            image=Image.fromarray(transform(image=self.image)["image"]))
        self.draw_image = self.canvas.create_image(
            0, 0, anchor="nw", image=self.PIL_image)

    def draw_bounding_box(self):
        self.canvas.delete(self.rect)
        print(self.bounding_box)
        self.rect = self.canvas.create_rectangle(self.bounding_box["p0"][0],
                                                 self.bounding_box["p0"][1],
                                                 self.bounding_box["p0"][0] +
                                                 self.bounding_box["width"],
                                                 self.bounding_box["p0"][1] + self.bounding_box["height"], outline="red")

    def load_next_file(self):
        self.file_index = self.file_index + 1
        if(self.file_index >= len(self.files)):
            quit()
        else:
            self.file = self.files[self.file_index]
            self.file_name = self.file.split(".")[0]
            self.load_image(
                bbox_file_name=self.files[self.file_index], type=self.data_type)
            self.init_bounding_box()

    def previous_image(self):
        if self.image_index.get() > 0:
            self.image_index.set(self.image_index.get() - 1)
            self.init_bounding_box()

    def next_image(self):
        if not self.is_bounding_box_saved.get():
            print("Bounding box not saved!!")
        elif self.is_bounding_box_saved.get() and self.image_index.get() + 1 >= self.image.shape[-1]:
            self.load_next_file()
        else:
            self.image_index.set(self.image_index.get() + 1)
            self.init_bounding_box()

    def init_bounding_box(self):
        if hasattr(self, "bounding_box"):
            self.bounding_box, self.bounding_box_file_name, is_bounding_box_saved = init_bounding_box(
                file_name=self.file, working_directory=self.data_directory, bounding_box=self.bounding_box)
        else:
            self.bounding_box, self.bounding_box_file_name, is_bounding_box_saved = init_bounding_box(
                file_name=self.file, working_directory=self.data_directory)
        self.file_variable.set(self.bounding_box_file_name)
        self.is_bounding_box_saved.set(is_bounding_box_saved)
        self.draw_MRI_image()
        self.draw_bounding_box()

    def load_image(self, bbox_file_name, type):
        self.image_index.set(0)

        bbox_file = open(os.path.join(
            self.data_directory, bbox_file_name), "r")
        bbox_file = json.load(bbox_file)
        image_file = open(os.path.join(
            *bbox_file["image_location"].split("\\")), "r")
        self.image = np.array(json.load(image_file))
        self.image = np.uint8((self.image / self.image.max()) * 255)

    def remove_image(self): 
        bbox_file_location =  os.path.join(self.data_directory, self.bounding_box_file_name)
        image_file_location =  bbox_file_location.replace("boundingbox", "image")
        os.remove(bbox_file_location)
        os.remove(image_file_location)
    
    def save_bounding_box(self):
        self.is_bounding_box_saved.set(True)
        save_data = copy.deepcopy(self.bounding_box)


        
        image = self.image.tolist()
        bbox_file_location =  os.path.join(self.data_directory, self.bounding_box_file_name)
        image_file_location =  bbox_file_location.replace("boundingbox", "image")
        print(image_file_location)
        save_data["image_location"] = image_file_location

        bbox_json = json.dumps(save_data)
        f = open(bbox_file_location, "w")
        f.write(bbox_json)
        f.close()
        image_json = json.dumps(self.image.tolist())
        f = open(image_file_location, "w")
        f.write(image_json)
        f.close()
        #save_data(self.bounding_box, self.bounding_box_file_name)

    def mouse_clicked(self, event):
        #self.x0 = event.x
        #self.y0 = event.y
        print(event)

    def mouse_released(self, event):
        self.is_dragging = False
        self.is_dragging_left = False
        self.is_dragging_right = False
        self.is_dragging_top = False
        self.is_dragging_bottom = False
        #print(self.x0, self.y0)
        #self.bounding_box["p0"] = (self.x0, self.y0)
        #self.bounding_box["width"] = event.x - self.x0
        #self.bounding_box["height"] = event.y - self.y0
        # self.draw_bounding_box()
        print(event)

    def mouse_motion(self, event):
        x = self.bounding_box["p0"][0]
        y = self.bounding_box["p0"][1]
        width = self.bounding_box["width"]
        height = self.bounding_box["height"]
        if event.x < (x + width / 3) and event.y > y and event.y < y + height and (self.is_dragging_left or not self.is_dragging):
            self.is_dragging_left = True
            self.bounding_box["p0"] = (event.x, y)
            self.bounding_box["width"] = width + (x - event.x)
        elif event.x > (x + width - (width / 3)) and event.y > y and event.y < y + height and (self.is_dragging_right or not self.is_dragging):
            self.is_dragging_right = True
            self.bounding_box["width"] = event.x - x
        elif event.y < (y + height / 3) and event.x > x and event.x < x + width and (self.is_dragging_top or not self.is_dragging):
            self.is_dragging_top = True
            self.bounding_box["p0"] = (x, event.y)
            self.bounding_box["height"] = height + (y - event.y)
        elif event.y > (y + (height - height / 3)) and event.x > x and event.x < x + width and (self.is_dragging_bottom or not self.is_dragging):
            self.is_dragging_bottom = True
            self.bounding_box["height"] = event.y - y
        self.is_dragging = True
        self.is_bounding_box_saved.set(False)
        #self.bounding_box["p0"] = (self.x0, self.y0)
        #self.bounding_box["width"] = event.x - self.x0
        #self.bounding_box["height"] = event.y - self.y0
        self.draw_bounding_box()


def gui_bounding_box_drawer():
    datasource_type = get_datasource_type()
    root = Tk()
    bounding_box_drawer = BoundingBoxDrawer(datasource_type)
    root.geometry("800x800+50+0")
    root.mainloop()


def get_datasource_type():
    while(True):
        data_source = input("Choose a data source\n"
                            "M - Miccai2017\n"
                            "S - Stacom2019\n")
        if data_source[0].upper() == 'M':
            return Datasource.MICCAI2017
        elif data_source[0].upper() == 'S':
            return Datasource.STACOM2019


gui_bounding_box_drawer()
#run_simple_bounding_box_drawer(Datasource.MICCAI2017, MICCAI2017_WORKING_DIRECTORY, miccai2017_folders=miccai2017_folders, mat_files=mat_files, display_console_options=display_console_options)

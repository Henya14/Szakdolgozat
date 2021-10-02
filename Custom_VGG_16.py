from VGG_Convolutional_Module import VGG_Convolutional_Module
from VGG_FC_Module import VGG_FC_Module
from torch import nn

class Custom_VGG_16(nn.Module):
    def __init__(self):
        super(Custom_VGG_16, self).__init__()
        self.network = nn.Sequential(
            VGG_Convolutional_Module(1, 64, 2),
            VGG_Convolutional_Module(64, 128, 2),
            VGG_Convolutional_Module(128, 256, 3),
            VGG_Convolutional_Module(256, 512, 3),
            VGG_Convolutional_Module(512, 512, 3),
            nn.Flatten(),
            VGG_FC_Module()
        )

    def forward(self, x):
        return self.network(x)
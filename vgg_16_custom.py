from vgg_convolutional_module import VGGConvolutionalModule
from vgg_fc_module import VGGFCModule
from torch import nn

class CustomVGG16(nn.Module):
    def __init__(self):
        super(CustomVGG16, self).__init__()
        self.network = nn.Sequential(
            VGGConvolutionalModule(1, 64, 2),
            VGGConvolutionalModule(64, 128, 2),
            VGGConvolutionalModule(128, 256, 4),
            VGGConvolutionalModule(256, 512, 4),
            VGGConvolutionalModule(512, 512, 6),
            nn.Flatten(),
            VGGFCModule()
        )

    def forward(self, x):
        return self.network(x)
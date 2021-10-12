from torch import nn

from resnet_modules import ResNetConvolutionalNetwork, ResNetFCNetwork


class CustomResNet(nn.Module):

    def __init__(self):
        super(CustomResNet, self).__init__()
        self.network = nn.Sequential(ResNetConvolutionalNetwork(),
                                     nn.Flatten(),
                                     ResNetFCNetwork(5*5*512),
                                     )

    def forward(self, x):
        return self.network(x)

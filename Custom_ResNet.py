from torch import nn

from ResNet_Modules import ResNet_Convolutional_Network, ResNet_FC_Network


class Custom_ResNet(nn.Module):

    def __init__(self):
        super(Custom_ResNet, self).__init__()
        self.network = nn.Sequential(ResNet_Convolutional_Network(),
                                     nn.Flatten(),
                                     ResNet_FC_Network(5*5*512),
                                     )

    def forward(self, x):
        return self.network(x)

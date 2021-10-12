from torch import nn
from torch.nn.modules.activation import ReLU
from torch.nn.modules.linear import Linear


class BatchNorm_Conv2D_Layer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding="same"):
        super(BatchNorm_Conv2D_Layer, self).__init__()
        self.network = nn.Sequential(nn.BatchNorm2d(num_features=in_channels),
                                     nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, padding=padding, stride=stride, bias=False))

    def forward(self, x):
        return self.network(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, are_channels_halved=False):
        super(ResidualBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.are_channels_halved = are_channels_halved
        first_layer_padding = 1 if self.are_channels_halved == 1 else "same"
        first_layer_stride = 2 if self.are_channels_halved else 1

        self.BatchNorm_Conv2D_Layer_1 = BatchNorm_Conv2D_Layer(
            in_channels=in_channels, out_channels=out_channels, stride=first_layer_stride, padding=first_layer_padding)
        self.Relu_1 = nn.LeakyReLU()
        self.BatchNorm_Conv2D_Layer_2 = BatchNorm_Conv2D_Layer(
            in_channels=out_channels, out_channels=out_channels, stride=1, padding="same")
        self.Relu_2 = nn.LeakyReLU()
        self.shortcut = nn.Sequential(nn.BatchNorm2d(num_features=self.in_channels), nn.Conv2d(in_channels=self.in_channels, out_channels=self.out_channels,
                                                                                               kernel_size=1, stride=2, padding="valid", bias=False))if self.are_channels_halved else None

    def forward(self, x):
        result = self.BatchNorm_Conv2D_Layer_1(x)
        result = self.Relu_1(result)

        result = self.BatchNorm_Conv2D_Layer_2(result)

        if self.are_channels_halved:
            x = self.shortcut(x)

        result = result + x
        return self.Relu_2(result)

    def change_dimensions_of_x(self, x, in_channels, out_channels):
        return


class ResNet_Convolutional_Network(nn.Module):
    def __init__(self):
        super(ResNet_Convolutional_Network, self).__init__()

        self.network = nn.Sequential(
            BatchNorm_Conv2D_Layer(
                in_channels=1, out_channels=64, kernel_size=7, stride=2, padding="valid"),
            nn.MaxPool2d(kernel_size=3, stride=2),
            *[ResidualBlock(in_channels=64, out_channels=64)
              for i in range(3)],
            ResidualBlock(in_channels=64, out_channels=128,
                          are_channels_halved=True),
            *[ResidualBlock(in_channels=128, out_channels=128)
              for i in range(3)],
            ResidualBlock(in_channels=128, out_channels=256,
                          are_channels_halved=True),
            *[ResidualBlock(in_channels=256, out_channels=256)
              for i in range(5)],
            ResidualBlock(in_channels=256, out_channels=512,
                          are_channels_halved=True),
            *[ResidualBlock(in_channels=512, out_channels=512)
              for i in range(2)],
            nn.AvgPool2d(kernel_size=3, stride=1)
        )

    def forward(self, x):
        return self.network(x)


class ResNet_FC_Network(nn.Module):
    def __init__(self, in_features):
        super(ResNet_FC_Network, self).__init__()
        self.network = nn.Sequential(
            nn.BatchNorm1d(num_features=in_features),
            nn.Linear(in_features=in_features, out_features=1024, bias=False),
            nn.LeakyReLU(),
            nn.BatchNorm1d(num_features=1024),
            nn.Linear(in_features=1024, out_features=4),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.network(x)

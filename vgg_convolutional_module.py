from torch import nn


class VGGConvolutionalModule(nn.Module):
    def __init__(self, in_channels, out_channels, num_of_convolutions, use_skip_connection=False):
        super(VGGConvolutionalModule, self).__init__()

        self.conv_layers = nn.ModuleList([nn.BatchNorm2d(num_features=in_channels),
                                          nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                                    kernel_size=3, stride=1, padding="same", bias=False)])
        for i in range(1, num_of_convolutions):
            self.conv_layers.extend([nn.BatchNorm2d(num_features=out_channels),
                                     nn.Conv2d(in_channels=out_channels, out_channels=out_channels,
                                               kernel_size=3, stride=1, padding="same", bias=False)])
        self.relu_layers = nn.ModuleList(
            [nn.LeakyReLU() for i in range(num_of_convolutions)])
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.num_of_convolutions = num_of_convolutions
        self.use_skip_connection = use_skip_connection

    def forward(self, x):
        x_cache = {"x0": x}
        for i in range(1, self.num_of_convolutions + 1):
            x = x_cache[f'x{i-1}']
            x = self.conv_layers[i-1](x)
            if i % 2 == 1 and self.use_skip_connection:
                x = x + x_cache[f'x{i-2}']
            x = self.relu_layers[i-1](x)
            x_cache[f'x{i}'] = x
        x = self.max_pool(x)
        return x

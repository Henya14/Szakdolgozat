from torch import nn

class VGG_FC_Module(nn.Module):
    def __init__(self):
        super(VGG_FC_Module, self).__init__()
        modules = [nn.Linear(in_features=8*8*512, out_features=4096),
                   nn.ReLU(),
                   nn.Linear(in_features=4096, out_features=4096),
                   nn.ReLU()]
        i = 1
        while int(4096 / (i * 2)) >= 4:
            modules.extend([nn.Linear(in_features=int(4096/i),
                           out_features=int(4096 / (i * 2))), nn.ReLU()])
            i = i * 2
        self.FC_modules = nn.Sequential(*modules)

    def forward(self, x):
        return self.FC_modules(x)
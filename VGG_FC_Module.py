from torch import nn


class VGG_FC_Module(nn.Module):
    def __init__(self):
        super(VGG_FC_Module, self).__init__()

        #i = 1
        # while int(4096 / (i * 2)) >= 4:
        #    modules.extend([nn.Linear(in_features=int(4096/i),
        #                   out_features=int(4096 / (i * 2))), nn.LeakyReLU()])
        #    i = i * 2
        self.FC_modules = nn.Sequential(nn.Linear(in_features=8*8*512, out_features=4096),
                                        nn.LeakyReLU(),
                                        nn.Linear(in_features=4096,
                                                  out_features=4096),
                                        nn.LeakyReLU(),
                                        nn.Linear(in_features=4096,
                                                  out_features=2048),
                                        nn.LeakyReLU(),
                                        nn.Linear(in_features=2048,
                                                  out_features=1024),
                                        nn.LeakyReLU(),
                                        nn.Linear(in_features=1024,
                                                  out_features=4),
                                        nn.LeakyReLU(), )

    def forward(self, x):
        return self.FC_modules(x)

from torch import nn


class VGGFCModule(nn.Module):
    def __init__(self):
        super(VGGFCModule, self).__init__()

        #i = 1
        # while int(4096 / (i * 2)) >= 4:
        #    modules.extend([nn.Linear(in_features=int(4096/i),
        #                   out_features=int(4096 / (i * 2))), nn.LeakyReLU()])
        #    i = i * 2
        self.FC_modules = nn.Sequential(
            nn.Dropout(inplace=True),
            nn.Linear(in_features=8*8*512, out_features=4096, bias=True),
            nn.LeakyReLU(),
            nn.Dropout(inplace=True),
            nn.Linear(in_features=4096,
                      out_features=4096, bias=True),
            nn.LeakyReLU(),
            nn.Dropout(inplace=True),
            nn.Linear(in_features=4096,
                      out_features=2048, bias=True),
            nn.LeakyReLU(),
            nn.Dropout(inplace=True),
            nn.Linear(in_features=2048,
                      out_features=1024, bias=True),
            nn.LeakyReLU(),
            nn.Linear(in_features=1024,
                      out_features=4),
            nn.LeakyReLU())

    def forward(self, x):
        return self.FC_modules(x)

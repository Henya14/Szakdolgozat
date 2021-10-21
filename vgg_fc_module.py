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
            nn.BatchNorm1d(num_features=8*8*512),
            nn.Linear(in_features=8*8*512, out_features=4096, bias=False),
            nn.LeakyReLU(),
            nn.BatchNorm1d(num_features=4096),
            nn.Linear(in_features=4096,
                      out_features=4096, bias=False),
            nn.LeakyReLU(),
            nn.BatchNorm1d(num_features=4096),
            nn.Linear(in_features=4096,
                      out_features=2048, bias=False),
            nn.LeakyReLU(),
            nn.BatchNorm1d(num_features=2048),
            nn.Linear(in_features=2048,
                      out_features=1024, bias=False),
            nn.LeakyReLU(),
            nn.BatchNorm1d(num_features=1024),
            nn.Linear(in_features=1024,
                      out_features=4),
            nn.LeakyReLU(), )

    def forward(self, x):
        return self.FC_modules(x)

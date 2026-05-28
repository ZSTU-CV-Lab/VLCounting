"""
Counter modules.
"""
from torch import nn
import torch

def get_counter(cfg):
    counter_name = cfg.MODEL.counter
    if counter_name == 'density_x16':
        return DensityX16(counter_dim=cfg.MODEL.counter_dim)
    else:
        raise NotImplementedError
        

class DensityX16(nn.Module):
    def __init__(self, counter_dim):
        super().__init__()
        '''
        self.regressor =  nn.Sequential(
                            nn.Conv2d(counter_dim, 196, 7, padding=3),
                            nn.ReLU(),
                            nn.UpsamplingBilinear2d(scale_factor=2),
                            nn.Conv2d(196, 128, 5, padding=2),
                            nn.ReLU(),
                            nn.UpsamplingBilinear2d(scale_factor=2),
                            nn.Conv2d(128, 64, 3, padding=1),
                            nn.ReLU(),
                            nn.UpsamplingBilinear2d(scale_factor=2),
                            nn.Conv2d(64, 32, 1),
                            nn.ReLU(),
                            nn.UpsamplingBilinear2d(scale_factor=2),
                            nn.Conv2d(32, 1, 1),
                            nn.ReLU()
                                )
        '''

        self.output_count = nn.Sequential(
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU()
        )

        self.query_conv = nn.Linear(in_features=256, out_features=128, bias=True)
        self.key_conv = nn.Linear(in_features=1, out_features=1, bias=True)

        self._weight_init_()
        
    def forward(self, features):
        proj_feat = self.query_conv(features.flatten(2)[:,0:256,:].permute(0,2,1)).permute(0,2,1)
        patches_feat = self.key_conv(features.flatten(2)[:,256:257,:].permute(0,2,1))
        sim = torch.bmm(proj_feat,patches_feat).squeeze(dim=2)
        count = self.output_count(sim) #self.output_count(self.regressor_count(features).squeeze(dim=3).squeeze(dim=2))#.sum(dim=1,keepdim=True)

        return count, count
        
    def _weight_init_(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                # nn.init.kaiming_uniform_(
                #         m.weight, 
                #         mode='fan_in', 
                #         nonlinearity='relu'
                #         )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

"""
Class agnostic counting
Feature extractors for exemplars.
"""
from torch import nn
from einops.layers.torch import Rearrange, Reduce
import torch

class DirectPooling(nn.Module):
    def __init__(self, input_dim, hidden_dim, repeat_times=1, use_scale_embedding=True, scale_number=20):
        super().__init__()
        self.repeat_times = repeat_times
        self.use_scale_embedding = use_scale_embedding

        #self.patch2query = nn.Linear(input_dim, hidden_dim)  # align the patch feature dim to query patch dim.

        #self.c1 = nn.Conv2d(1024, 64,kernel_size=1)
        #self.c2 = nn.Conv1d(20, 16, kernel_size=1)
        #self.expand1 = nn.Conv1d(3, 16, kernel_size=1)

        self.token = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=2, p2=2),
                                   nn.Linear((1024 * 2 ** 2), 256)) # 16
        #self.token1 = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=4, p2=4),
        #                           nn.Linear((64 * 4 ** 2), 256))  # 4
        #self.token2 = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=1, p2=1),
        #                           nn.Linear((64 * 1 ** 2), 256))  #64

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # pooling used for the query patch feature
        self._weight_init_()


    def forward(self, patch_feature, scale_index=None):
        bs = int(patch_feature.shape[0]/3)
        batch_num_patches = 3
        patch_feature = self.token((patch_feature))  #(self.avgpool(patch_feature).flatten(1))  #(self.token((patch_feature)) )   #(self.avgpool(patch_feature).flatten(1))  #self.token((patch_feature))## bs X patchnumber X feature_dim
        #patch_feature1 = self.token1(self.c1(patch_feature))

        #patch_feature = self.c2(torch.cat((patch_feature0,patch_feature1),dim=1))

        #self.patch2query
        patch_feature = (patch_feature) \
            .view(bs, batch_num_patches,16, -1) \
            .repeat_interleave(self.repeat_times, dim=1) \
            .contiguous()
        # .permute(1, 0, 2) \
        patch_feature = patch_feature.mean(dim=1)
        patch_feature = (patch_feature).permute(1,0,2)  #self.expand

        return patch_feature

    def _weight_init_(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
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


def build_ori_epf_extractor(cfg):
    extractor_name = cfg.MODEL.epf_extractor
    input_dim = 1024 if cfg.MODEL.backbone_layer == 'layer3' else 2048
    if extractor_name == 'direct_pooling':
        return DirectPooling(input_dim=input_dim,
                             hidden_dim=cfg.MODEL.hidden_dim,
                             repeat_times=cfg.MODEL.repeat_times,
                             use_scale_embedding=cfg.MODEL.ep_scale_embedding,
                             scale_number=cfg.MODEL.ep_scale_number)
    else:
        raise NotImplementedError

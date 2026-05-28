"""
Class agnostic counting
Feature extractors for exemplars.
"""
from torch import nn
from einops.layers.torch import Rearrange, Reduce
from functools import partial
import torch
import math
import torch.nn.functional as F

class DirectPooling(nn.Module):
    def __init__(self, input_dim, hidden_dim, repeat_times=1, use_scale_embedding=True, scale_number=20):
        super().__init__()
        self.repeat_times = repeat_times
        self.use_scale_embedding = use_scale_embedding
        self.patch2query = nn.Linear(256, 256)  #self.patch2query = nn.Linear(input_dim, hidden_dim) # align the patch feature dim to query patch dim.
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # pooling used for the query patch feature

        self.token_num = 84
        self.forward_mlpmixer1 = MLPMixer(image_size=22, patch_size=2, num_patches=self.token_num, dim=256, depth=1, num_classes=4)

        self.query_num = 16
        self.token_compress = nn.Conv1d(in_channels=1024, out_channels=self.query_num, kernel_size=1)


        self.dynamic_query_conv = nn.Sequential(
            nn.Conv1d(in_channels=self.query_num, out_channels=self.query_num * 2, kernel_size=1),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=128),
            nn.ReLU(),
            nn.Conv1d(in_channels=self.query_num * 2, out_channels=self.query_num,
                      kernel_size=1),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=1))

        self.ori_compress = nn.Sequential(nn.Conv2d(in_channels=1024, out_channels=256, kernel_size=1),
                                          nn.ReLU(),
                                          nn.Conv2d(in_channels=256, out_channels=256, kernel_size=7,padding=3,stride=2),
                                          nn.ReLU(),
                                          nn.Conv2d(in_channels=256, out_channels=256, kernel_size=7, padding=3,
                                                    stride=2),
                                          )
        #self.token_conv = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=11, padding=5)

        self.token = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=2, p2=2),
                                   nn.Linear((256 * 2 ** 2), 256))  # 64

        #self.token1 = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=8, p2=8),
        #                            nn.Linear((128 * 8 ** 2), 256), )  # 16
        #self.token2 = nn.Sequential(Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=16, p2=16),
         #                          nn.Linear((128 * 16 ** 2), 256), )  # 4

        self.head = MLPMixer(image_size=22, patch_size=2, num_patches=16, dim=256, depth=1, num_classes=4)
        #self.head2 = MLPMixer(image_size=22, patch_size=2, num_patches=16, dim=256, depth=1, num_classes=4)
        #self.head3 = MLPMixer(image_size=22, patch_size=2, num_patches=4, dim=256, depth=1, num_classes=4)

        self.activation = nn.Tanh()
        self._weight_init_()

        if self.use_scale_embedding:
            self.scale_embedding = nn.Embedding(scale_number, hidden_dim)

    def forward(self, patch_feature, scale_index=None):
        bs = int(patch_feature.shape[0])
        batch_num_patches = 3

        patch_token = (self.ori_compress(patch_feature)) # bs X patchnumber X feature_dim

        patch_feature = self.head(self.token((patch_token))) # (self.avgpool(patch_feature).flatten(1))  #(self.token((patch_feature)) )   #(self.avgpool(patch_feature).flatten(1))  #self.token((patch_feature))## bs X patchnumber X feature_dim
        # patch_feature1 = self.token1(self.c1(patch_feature))

        # patch_feature = self.c2(torch.cat((patch_feature0,patch_feature1),dim=1))

        # self.patch2query
        patch_feature = (patch_feature) \
            .view(bs, 16, -1) \
            .repeat_interleave(self.repeat_times, dim=1) \
            .contiguous()
        # .permute(1, 0, 2) \
        #patch_feature = patch_feature.mean(dim=1)
        patch_feature = (patch_feature).permute(1, 0, 2)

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

def build_epf_extractor(cfg):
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

class PreNormResidual(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.fn(x) + x #self.fn(self.norm(x)) + x

def FeedForward(dim, expansion_factor = 4, dropout = 0., dense = nn.Linear,num_patch=0):
    return nn.Sequential(
        dense(dim, dim * expansion_factor),
        nn.ReLU(),
        nn.Dropout(dropout),
        dense(dim * expansion_factor, dim),
        nn.ReLU(),
        nn.Dropout(dropout)
    )

def MLPMixer(*, image_size, patch_size, dim, depth,num_patches,in_channel=128, num_classes, expansion_factor = 4, dropout = 0.2):
    assert (image_size % patch_size) == 0, 'image must be divisible by patch size'
    num_patches = num_patches#(image_size // patch_size) ** 2
    chan_first, chan_last = partial(nn.Conv1d, kernel_size = 1), nn.Linear

    return nn.Sequential(
    *[nn.Sequential(
    PreNormResidual(dim, FeedForward(num_patches, expansion_factor, dropout, chan_first,num_patch=num_patches)),
    #nn.BatchNorm1d(num_patches),
    PreNormResidual(dim, FeedForward(dim, expansion_factor, dropout, chan_last,num_patch=num_patches)),
                #nn.BatchNorm1d(num_patches)
            ) for _ in range(depth)],
    )

class SPPLayer(torch.nn.Module):

    def __init__(self, num_levels, pool_type='avg_pool'):
        super(SPPLayer, self).__init__()

        self.num_levels = num_levels
        self.pool_type = pool_type

    def forward(self, x):
        num, c, h, w = x.size() # num:样本数量 c:通道数 h:高 w:宽
        for i in range(self.num_levels):
            level = i+1
            kernel_size = (math.ceil(h / level), math.ceil(w / level))
            stride = (math.ceil(h / level), math.ceil(w / level))
            pooling = (math.floor((kernel_size[0]*level-h+1)/2), math.floor((kernel_size[1]*level-w+1)/2))

            # 选择池化方式
            if self.pool_type == 'max_pool':
                tensor = F.max_pool2d(x, kernel_size=kernel_size, stride=stride, padding=pooling).view(num, -1, 256)#.view(num, -1)
            else:
                tensor = F.avg_pool2d(x, kernel_size=kernel_size, stride=stride, padding=pooling).view(num, -1, 256)#.view(num, -1)

            # 展开、拼接
            if (i == 0):
                x_flatten = tensor #tensor.view(num, 1,-1)
            else:
                x_flatten = torch.cat((x_flatten, tensor), 1)
        return x_flatten
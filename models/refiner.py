"""
Feature refiner class for Class Agnostic Object counting.
"""
import torch
from torch import nn
import copy
from functools import partial

# for cyclemlp
import math
from torch import Tensor
from torch.nn import init
from torch.nn.modules.utils import _pair
from torchvision.ops.deform_conv import deform_conv2d as deform_conv2d_tv

'''
CycleMLP
'''


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CycleFC(nn.Module):
    """
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size,  # re-defined kernel_size, represent the spatial area of staircase FC
            stride: int = 1,
            padding: int = 0,
            dilation: int = 1,
            groups: int = 1,
            bias: bool = True,
    ):
        super(CycleFC, self).__init__()

        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
        if stride != 1:
            raise ValueError('stride must be 1')
        if padding != 0:
            raise ValueError('padding must be 0')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, 1, 1))  # kernel size == 1

        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        self.register_buffer('offset', self.gen_offset())

        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def gen_offset(self):
        """
        offset (Tensor[batch_size, 2 * offset_groups * kernel_height * kernel_width,
            out_height, out_width]): offsets to be applied for each position in the
            convolution kernel.
        """
        offset = torch.empty(1, self.in_channels * 2, 1, 1)
        start_idx = (self.kernel_size[0] * self.kernel_size[1]) // 2
        assert self.kernel_size[0] == 1 or self.kernel_size[1] == 1, self.kernel_size
        for i in range(self.in_channels):
            if self.kernel_size[0] == 1:
                offset[0, 2 * i + 0, 0, 0] = 0
                offset[0, 2 * i + 1, 0, 0] = (i + start_idx) % self.kernel_size[1] - (self.kernel_size[1] // 2)
            else:
                offset[0, 2 * i + 0, 0, 0] = (i + start_idx) % self.kernel_size[0] - (self.kernel_size[0] // 2)
                offset[0, 2 * i + 1, 0, 0] = 0
        return offset

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input (Tensor[batch_size, in_channels, in_height, in_width]): input tensor
        """
        B, C, H, W = input.size()
        return deform_conv2d_tv(input, self.offset.expand(B, -1, H, W), self.weight, self.bias, stride=self.stride,
                                padding=self.padding, dilation=self.dilation)

    def extra_repr(self) -> str:
        s = self.__class__.__name__ + '('
        s += '{in_channels}'
        s += ', {out_channels}'
        s += ', kernel_size={kernel_size}'
        s += ', stride={stride}'
        s += ', padding={padding}' if self.padding != (0, 0) else ''
        s += ', dilation={dilation}' if self.dilation != (1, 1) else ''
        s += ', groups={groups}' if self.groups != 1 else ''
        s += ', bias=False' if self.bias is None else ''
        s += ')'
        return s.format(**self.__dict__)


class CycleMLP(nn.Module):
    def __init__(self, dim, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.mlp_c = nn.Linear(dim, dim, bias=qkv_bias)

        self.sfc_h = CycleFC(dim, dim, (1, 3), 1, 0)
        self.sfc_w = CycleFC(dim, dim, (3, 1), 1, 0)

        self.reweight = Mlp(dim, dim // 4, dim * 3)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, a):
        B, H, W, C = x.shape
        h = self.sfc_h(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        w = self.sfc_w(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        c = self.mlp_c(x)

        x = h * a[0] + w * a[1] + c * a[2]

        x = self.proj(x)
        x = self.proj_drop(x)

        return x


'''
Self similarity module
'''


class SelfSimilarityModule(nn.Module):
    def __init__(self, hidden_dim, proj_dim, layer_number):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(SelfSimilarityLayer(hidden_dim=hidden_dim, proj_dim=proj_dim)) for i in range(layer_number)])

    def forward(self, features, patches):
        for layer in self.layers:
            features, patches = layer(features, patches)
        return features, patches


'''
Layer in self similarity module
'''


class SelfSimilarityLayer(nn.Module):
    def __init__(self, hidden_dim, proj_dim, dropout_rate=0.0):
        super().__init__()
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim

        self.query_conv = nn.Linear(hidden_dim, proj_dim)
        self.key_conv = nn.Linear(hidden_dim, proj_dim)
        self.value_conv = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.norm = nn.LayerNorm(hidden_dim)

        self.gamma = nn.Parameter(torch.zeros(1))
        self.post_conv = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
                                       nn.ReLU())

        self.softmax = nn.Softmax(dim=-1)
        self.patches_num = 1
        self.cyclemlp = CycleMLP(dim=256)
        self.reweight = Mlp(256 * self.patches_num, 256 // 4, 3)
        self.reweight_ex = Mlp(256, 256 // 4, self.patches_num)

        self._weight_init_()

    def forward(self, features, patches):
        """
            inputs :
                x : input feature maps (B X C X W X H)
                patches: feature vectors of exemplar patches (query_number X B X C)
            returns :
                out : self attention value + input feature
                attention: B X N X N (N is Width*Height)
        """
        m_batchsize, C, width, height = features.size()
        # patches_post = patches.unsqueeze(dim=3).unsqueeze(dim=4).expand(3,m_batchsize,C,width,height).permute(1,0,2,3,4).reshape(m_batchsize,3*C,width,height)
        # appended_features = torch.cat((features, patches_post), dim=1)  # 256, 3*256

        reweight = self.reweight(patches.permute(1, 0, 2).reshape(m_batchsize, C * self.patches_num)).permute(1,
                                                                                                              0).softmax(
            dim=0).unsqueeze(2).unsqueeze(2).unsqueeze(2)
        out_feat = self.cyclemlp(features.permute(0, 2, 3, 1), reweight).permute(0, 3, 1, 2)
        out_feat = out_feat + features

        features_self = torch.bmm(features.view(m_batchsize, -1, width * height),
                                  features.view(m_batchsize, -1, width * height).permute(0, 2, 1))
        atten_ex = self.reweight_ex(features_self).softmax(dim=-1).permute(2, 0, 1)
        patches = patches * atten_ex + patches

        out_patch = patches

        return self.post_conv(out_feat), out_patch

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


class PreNormResidual(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.fn(x) + x  # self.fn(self.norm(x)) + x


def FeedForward(dim, expansion_factor=4, dropout=0., dense=nn.Linear, num_patch=0):
    return nn.Sequential(
        dense(dim, dim * expansion_factor),
        nn.ReLU(),
        nn.Dropout(dropout),
        dense(dim * expansion_factor, dim),
        nn.ReLU(),
        nn.Dropout(dropout)
    )


def MLPMixer(*, image_size, patch_size, dim, depth, num_patches, in_channel=128, num_classes, expansion_factor=4,
             dropout=0.2):
    assert (image_size % patch_size) == 0, 'image must be divisible by patch size'
    num_patches = num_patches  # (image_size // patch_size) ** 2
    chan_first, chan_last = partial(nn.Conv1d, kernel_size=1), nn.Linear

    return nn.Sequential(
        *[nn.Sequential(
            PreNormResidual(dim,
                            FeedForward(num_patches, expansion_factor, dropout, chan_first, num_patch=num_patches)),
            nn.BatchNorm1d(num_patches),
            PreNormResidual(dim, FeedForward(dim, expansion_factor, dropout, chan_last, num_patch=num_patches)),
            nn.BatchNorm1d(num_patches)
        ) for _ in range(depth)],
    )


class NoneRefiner(object):
    def __init__(self):
        pass

    def __call__(self, features, patches):
        return features, patches


def build_refiner(cfg):
    refiner_name = cfg.MODEL.refiner
    # print(refiner_name)

    if refiner_name == 'self_similarity_module':
        return SelfSimilarityModule(hidden_dim=cfg.MODEL.hidden_dim,
                                    proj_dim=cfg.MODEL.refiner_proj_dim,
                                    layer_number=cfg.MODEL.refiner_layers)
    elif refiner_name == 'none':
        return NoneRefiner()
    else:
        raise NotImplementedError


if __name__ == '__main__':
    refiner = SelfSimilarityModule(hidden_dim=256,
                                   proj_dim=128,
                                   layer_number=1)

    imgF = torch.rand(5, 256, 12, 12)
    patchF = torch.rand(3, 5, 256)

    feature, patch = refiner(imgF, patchF)


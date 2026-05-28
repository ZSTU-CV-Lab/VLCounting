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
from typing import Optional
class AttentionPooling(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim: int = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim**-0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.id = nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q = self.q(x[:, 0]).unsqueeze(1).reshape(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        q = q * self.scale
        v = self.v(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = q @ k.transpose(-2, -1)
        attn = self.id(attn)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x_cls = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        x_cls = self.proj(x_cls)
        x_cls = self.proj_drop(x_cls)

        return x_cls


class DensityX16(nn.Module):
    def __init__(self, counter_dim):
        super().__init__()


        self.output_count = nn.Sequential(
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU()
        )

        self.query_conv = nn.Linear(in_features=256, out_features=256, bias=True)
        self.key_conv = nn.Linear(in_features=1, out_features=128, bias=True)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, int(256)))
        self.attentionpooling = AttentionPooling(dim=256)
        self.atthead = nn.Linear(256, 1)

        self._weight_init_()
        
    def forward(self, features,is_train):
        proj_feat = self.query_conv(features.flatten(2)[:,0:256,:].permute(0,2,1)).permute(0,2,1)
        patches_feat = self.key_conv(features.flatten(2)[:,256:257,:].permute(0,2,1))
        count_token_in = (torch.bmm(proj_feat,patches_feat).squeeze(dim=2)).permute(0,2,1)#self.output_count(self.regressor_count(features).squeeze(dim=3).squeeze(dim=2))#.sum(dim=1,keepdim=True)

        if is_train:
            count_token = self.cls_token.expand(10, -1, -1)  # 10 batch size
        else:
            count_token = self.cls_token.expand(1, -1, -1)

        x_map_att = torch.cat((count_token,count_token_in), dim=1)

        count_token = self.attentionpooling(x_map_att) #+ count_token   #self attention mechanism

        count = self.atthead(count_token).squeeze(dim=2)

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

"""
Basic class agnostic counting model with backbone, refiner, matcher and counter.
"""
import torch
from torch import nn
import clip

class CACModel(nn.Module):
    """ Class Agnostic Counting Model"""
    
    def __init__(self,backbone,backbone_ori,backbone_feature, EPF_extractor,Ori_EPF_extractor, refiner, matcher, counter, hidden_dim):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            EPF_extractor: torch module of the feature extractor for patches. See epf_extractor.py
            repeat_times: Times to repeat each exemplar in the transformer decoder, i.e., the features of exemplar patches.
        """
        super().__init__()
        self.EPF_extractor = EPF_extractor
        self.Ori_EPF_extractor = Ori_EPF_extractor

        self.refiner = refiner
        self.matcher = matcher
        self.counter = counter

        self.backbone = backbone
        self.backbone_ori = backbone_ori
        self.backbone_feature = backbone_feature

        self.hidden_dim = hidden_dim
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        #self.vg_linear = nn.Linear(512,64)
        #self.vg_proj = nn.Conv1d(20, 1, kernel_size=1)
        self.clip_linear = nn.Linear(512, 256)

        self.clip_model, preprocess = clip.load("ViT-B/32", 'cuda',jit=False)

    def forward(self, samples: torch.Tensor, patches: torch.Tensor, patches_clip, clip_text_caption, is_train: bool):
        patches_ori = patches #_, patches_ori = patches['scale_embedding'], patches['patches']   #patches['scale_embedding'] is exemplar

        #with torch.no_grad():
        #    clip_text_feature_ori = (self.clip_model.encode_text(clip_text_caption.squeeze(dim=1)).float())

        features = self.backbone_feature(samples)
        features = self.input_proj(features)

        with torch.no_grad():
            patches_feature_first_ori_clip = self.clip_model.encode_image(patches_clip).float()
        patches_feature_first_ori_clip = self.clip_linear(patches_feature_first_ori_clip).unsqueeze(dim=0)

        patches_feature_ori = self.backbone_ori(patches_ori)
        patches_feature_first_ori = self.EPF_extractor(patches_feature_ori,None)  + patches_feature_first_ori_clip # + self.vg_proj(vg_feature)

        refined_feature11, patch_feature11 = self.refiner(features, patches_feature_first_ori)
        counting_feature11, corr_map = self.matcher(refined_feature11, patch_feature11)
        density_map, count = self.counter(counting_feature11)

        #a = patch_ori_feature.permute(1,0,2).view(count.shape[0],-1) #torch.cat((corr_map_aux.view(count.shape[0],-1),patch_ori_feature.permute(1,0,2).view(count.shape[0],-1)),dim=-1)
        b = patches_feature_first_ori#.permute(1,0,2).view(count.shape[0],-1) #torch.cat((corr_map.view(count.shape[0],-1),patch_feature_first.permute(1,0,2).view(count.shape[0],-1)),dim=-1)

        if not is_train:
            return corr_map, count, count
        else:
            return {'corr_map': corr_map, 'density_map': density_map, 'count': count, 'ori_patch':b, 'self_patch':b,
                    'aux_count':count}
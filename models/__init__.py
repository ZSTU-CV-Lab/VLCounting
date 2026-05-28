import torch

from models.backbone import build_backbone
from models.counter import get_counter
from models.epf_extractor import build_epf_extractor
from models.refiner import build_refiner
from models.matcher import build_matcher
from models.class_agnostic_counting_model import CACModel
from models.ori_epf_extractor import build_ori_epf_extractor

def build_model(cfg):
    backbone = build_backbone(cfg)

    backbone_ori = build_backbone(cfg)

    backbone_feature = build_backbone(cfg)

    epf_extractor = build_epf_extractor(cfg)
    ori_epf_extractor = build_ori_epf_extractor(cfg)
    refiner = build_refiner(cfg)
    matcher = build_matcher(cfg)
    counter = get_counter(cfg)
    model = CACModel(backbone,backbone_ori,backbone_feature, epf_extractor,ori_epf_extractor, refiner, matcher, counter, cfg.MODEL.hidden_dim)
    
    return model
    
    
    
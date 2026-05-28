"""
Training, evaluation and visualization functions
"""
import math
import os
#import sys
from typing import Iterable
from PIL import Image
import numpy as np
#from torchvision import transforms
import random
import transforms
import torch

import cv2
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm 
def xyxy2xywh(x):  # Convert bounding box format from [x1, y1, x2, y2] to [x, y, w, h]
    #y = torch.zeros(x.shape) if x.dtype is torch.float32 else np.zeros(x.shape)
    y = torch.zeros_like(x)
    y[:, 0] = (x[:, 0] + x[:, 2]) / 2
    y[:, 1] = (x[:, 1] + x[:, 3]) / 2
    y[:, 2] = x[:, 2] - x[:, 0]
    y[:, 3] = x[:, 3] - x[:, 1]
    return y


def xywh2xyxy(x):  # Convert bounding box format from [x, y, w, h] to [x1, y1, x2, y2]
    y = torch.zeros_like(x)
    y[:, 0] = (x[:, 0] - x[:, 2] / 2)
    y[:, 1] = (x[:, 1] - x[:, 3] / 2)
    y[:, 2] = (x[:, 0] + x[:, 2] / 2)
    y[:, 3] = (x[:, 1] + x[:, 3] / 2)
    return y


def train_one_epoch(model: torch.nn.Module,model_vg: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0):
    model.train()
    model_vg.train()
    criterion.train()
    loss_sum = 0
    loss_counting = 0
    loss_contrast = 0
    loss_counts = 0

    for idx, sample in enumerate(data_loader):
        img,img_vg, patches, targets = sample
        img_ori = img.to(device)
        img_vg = img_vg.to(device)

        img = img_ori
        img = transforms.Resize((320, 320))(img)
        random_scale_h = random.uniform(0.5, 1.2)
        random_scale_w = random.uniform(0.5, 1.2)
        rh = int(img.shape[2] * random_scale_h)
        rw = int(img.shape[3] * random_scale_w)
        img = transforms.Resize((rh, rw))(img)

        img = transforms.RandomErasing(probability=0.5)(img)

        #img = transforms.RandomHorizontalFlip(0.5)(img)
        #img = transforms.RandomVerticalFlip(0.5)(img)

        #patches['scale_embedding'] = patches['patches'].to(device)
        #patches['patches'] = transforms.RandomErasing(probability=0.5)(transforms.RandomResizedCrop(size=(640,640))(img))#transforms.Resize([512, 512])(img)#patches['patches'].to(device)

        density_map = targets['density_map'].to(device)
        pt_map = targets['pt_map'].to(device)

        text_embed = (targets['text_embed']).to(torch.int64).to(device)
        clip_text_caption = (targets['caption']).to(torch.int64).to(device)

        gt_bbox = []
        gt_box1 = torch.cat((targets['gtbox'][:, :, 0], targets['gtbox'][:, :, 2]), dim=-1)[:, 0].to(device)
        gt_box2 = torch.cat((targets['gtbox'][:, :, 0], targets['gtbox'][:, :, 2]), dim=-1)[:, 1].to(device)
        gt_box3 = torch.cat((targets['gtbox'][:, :, 0], targets['gtbox'][:, :, 2]), dim=-1)[:, 2].to(device)
        gt_bbox.append(xyxy2xywh(gt_box1))
        gt_bbox.append(xyxy2xywh(gt_box2))
        gt_bbox.append(xyxy2xywh(gt_box3))

        pred_box,vg_feature = model_vg(img_vg, text_embed)

        #crop the object as exemplar
        with torch.no_grad():
            p_size = 640
            patch_size = 128
            expand = 10
            box = xywh2xyxy(pred_box*640)
            for bs in range(img.shape[0]):
                x1, y1  = box[bs][0].int(),box[bs,1].int()
                x2, y2 = box[bs,2].int(),box[bs,3].int()
                if x1-expand<0:
                    x1 = 0
                else:
                    x1 = x1-expand
                if y1-expand<0:
                    y1 = 0
                else:
                    y1 = y1-expand
                if x2+expand>=p_size:
                    x2 = p_size-1
                else:
                    x2 = x2+expand
                if y2+expand>=p_size:
                    y2 = p_size-1
                else:
                    y2 = y2+expand

                if bs==0:
                    patch_input = (transforms.Resize(size=(patch_size,patch_size))(img_vg[bs, :, y1:y2, x1:x2].unsqueeze(dim=0)))
                else:
                    patch_input = torch.cat((patch_input,(transforms.Resize(size=(patch_size,patch_size))(img_vg[bs, :, y1:y2, x1:x2].unsqueeze(dim=0)))),dim=0)
                if bs ==1400:
                    b = (transforms.Resize(size=(patch_size,patch_size))(img_vg[bs, :, y1:y2, x1:x2])).cpu().detach().numpy()
                    plt.imsave('a.jpg', np.transpose((b - b.min()) / (b.max() - b.min()), (1, 2, 0)))

            patches['patches'] = patch_input
        patch_input_clip = transforms.Resize((224, 224))(patch_input)
        outputs = model(img, patch_input, patch_input_clip, clip_text_caption,is_train=True)

        dest = outputs['density_map']
        #if epoch < 5: # check if training process get stucked in local optimal.
        #    print(dest.sum().item(), density_map.sum().item(), dest.sum().item()*10000 / (img.shape[-2] * img.shape[-1]))

        # bounding box loss
        # GIoU_loss = GIoU_Loss(pred_box * (640 - 1), gt_box1, 640 - 1)
        # loss += GIoU_loss

        #l1_loss = Reg_Loss(pred_box * (640 - 1), gt_bbox_)
        index = random.choice([0,1,2])
        gt_bbox_ = gt_bbox[index]
        loss_box = F.l1_loss(pred_box, gt_bbox_/640,reduction='sum')  # l1_loss

        counting_loss, contrast_loss, counts_loss = criterion(outputs, density_map, pt_map)
        loss = counting_loss + loss_box      #+ counts_loss

        #counting_loss if isinstance(contrast_loss, int) else counting_loss + counts_loss + loss_box.item()  #counts_loss+ counting_loss, contrast_loss, counts_loss

        #if not math.isfinite(loss_value):
        #    continue

        loss_value = loss.item()

        loss_sum += loss_value

        loss_counting += counting_loss.item()
        loss_counts += counts_loss.item()
        loss_contrast += loss_box.item()

        optimizer.zero_grad()
        loss.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        if (idx + 1) % 10 == 0:
            print('Epoch: %d, %d / %d, loss: %.8f, counting loss: %.8f, contrast loss: %.8f, counts loss: %.8f'%(epoch, idx+1,
                                                                                              len(data_loader),
                                                                                              loss_sum / (idx+1),
                                                                                              loss_counting / (idx+1),
                                                                                              loss_contrast  / (idx+1),
                                                                                               loss_counts /(idx + 1)))

            # img_vg
            '''
            file_name = targets['filename'][0]
            file_path =  './DIR_OF_FSC147_DATASET/images_384_VarV2/' + file_name
            origin_img = cv2.resize(cv2.imread(file_path),(320,320))
            pointa1 = gt_box1[0,0:2].cpu().detach().numpy()
            pointb1 = gt_box1[0,2:4].cpu().detach().numpy()
            pointa2 = gt_box2[0, 0:2].cpu().detach().numpy()
            pointb2 = gt_box2[0, 2:4].cpu().detach().numpy()
            pointa3 = gt_box3[0, 0:2].cpu().detach().numpy()
            pointb3 = gt_box3[0, 2:4].cpu().detach().numpy()
            a = cv2.rectangle(origin_img, (int(pointa1[0]), int(pointa1[1])), (int(pointb1[0]), int(pointb1[1])), (0, 255, 0), 2)
            b = cv2.rectangle(a, (int(pointa2[0]), int(pointa2[1])), (int(pointb2[0]), int(pointb2[1])), (0, 255, 0),
                              2)
            c = cv2.rectangle(b, (int(pointa3[0]), int(pointa3[1])), (int(pointb3[0]), int(pointb3[1])), (0, 255, 0),
                              2)
            cv2.imwrite('./test/'+file_name+'.jpg',c)
            '''

    return loss_sum / len(data_loader)

@torch.no_grad()
def evaluate(model,model_vg, data_loader, device, output_dir):
    mae = 0
    mse = 0
    mae_aux = 0
    mse_aux = 0
    model.eval()
    model_vg.eval()
    for idx, sample in tqdm(enumerate(data_loader), total=len(data_loader)):
        img, img_vg, patches, targets = sample
        img = img.to(device)
        img_vg = img_vg.to(device)
        patches['scale_embedding'] = patches['patches'].to(device)
        #patches['patches'] = transforms.Resize([512, 512])(img) #patches['patches'].to(device)
        #patches['scale_embedding'] = patches['scale_embedding'].to(device)
        gtcount = targets['gtcount']
        text_embed = (targets['text_embed']).to(torch.int64).to(device)
        clip_text_caption = (targets['caption']).to(torch.int64).to(device)
        #img = transforms.Resize((320, 320))(img)
        with torch.no_grad():
            pred_box,vg_feature = (model_vg(img_vg, text_embed))
            pred_box = xywh2xyxy(pred_box*640)
            box = pred_box
            p_size = 640
            patch_size = 128
            expand = 10
            for bs in range(img.shape[0]):
                x1, y1 = box[bs][0].int(), box[bs, 1].int()
                x2, y2 = box[bs, 2].int(), box[bs, 3].int()
                if x1 - expand < 0:
                    x1 = 0
                else:
                    x1 = x1 - expand
                if y1 - expand < 0:
                    y1 = 0
                else:
                    y1 = y1 - expand
                if x2 + expand >= p_size:
                    x2 = p_size - 1
                else:
                    x2 = x2 + expand
                if y2 + expand >= p_size:
                    y2 = p_size - 1
                else:
                    y2 = y2 + expand
                if bs == 0:
                    patch_input = transforms.Resize(size=(patch_size, patch_size))(
                        img_vg[bs, :, y1:y2, x1:x2].unsqueeze(dim=0))
                else:
                    patch_input = torch.cat((patch_input, transforms.Resize(size=(patch_size, patch_size))(
                        img_vg[bs, :, y1:y2, x1:x2].unsqueeze(dim=0))), dim=0)
                if bs == 1000:
                    b = img_vg[bs, :, y1:y2, x1:x2].cpu().detach().numpy()
                    plt.imsave('a.jpg', np.transpose((b - b.min()) / (b.max() - b.min()), (1, 2, 0)))

            #patches['patches'] = patch_input
            patch_input_clip = transforms.Resize((224, 224))(patch_input)
            corr, outputs_aux, outputs = model(img, patch_input, patch_input_clip,clip_text_caption,is_train=False)


        error = torch.abs(outputs.sum() - gtcount.item()).item()
        mae += error
        mse += error ** 2

        error_aux = torch.abs(outputs_aux.sum() - gtcount.item()).item()
        mae_aux += error_aux
        mse_aux += error_aux ** 2

        #bounding box prediction
        if idx%1==0:
            file_name = targets['filename'][0]
            file_path = './DIR_OF_FSC147_DATASET/images_384_VarV2/' + file_name
            origin_img = cv2.resize(cv2.imread(file_path), (640, 640))
            pointa1 = pred_box[0,0:2].cpu().detach().numpy()
            pointb1 = pred_box[0, 2:4].cpu().detach().numpy()

            a = cv2.rectangle(origin_img, (int(pointa1[0]), int(pointa1[1])), (int(pointb1[0]), int(pointb1[1])),
                          (0, 255, 0), 2)
            cv2.imwrite('./test/' + file_name + '.jpg', a)

        
    mae = mae / len(data_loader)
    mse = mse / len(data_loader)
    mse = mse ** 0.5

    mae_aux = mae_aux / len(data_loader)
    mse_aux = mse_aux / len(data_loader)
    mse_aux = mse_aux ** 0.5

    with open(os.path.join(output_dir, 'result.txt'), 'a') as f:
        f.write('MAE %.2f, MSE %.2f \n'%(mae, mse))
    print('No Exemplar------MAE %.2f, MSE %.2f \n'%(mae, mse))
    print('Have Exemplar------MAE %.2f, MSE %.2f \n' % (mae_aux, mse_aux))
    return mae, mse

@torch.no_grad()
def visualization(cfg, model, model_vg, dataset, data_loader, device, output_dir):
    import matplotlib.pyplot as plt
    plt.switch_backend('agg')

    cmap = plt.cm.get_cmap('jet')
    visualization_dir = os.path.join(output_dir, 'visualizations')
    if not os.path.exists(visualization_dir):
        os.mkdir(visualization_dir)
    
    mae = 0
    mse = 0
    model.eval()
    model_vg.eval()
    for idx, sample in enumerate(data_loader):
        img, img_vg, patches, targets = sample
        img = img.to(device)
        img_vg = img_vg.to(device)
        patches['scale_embedding'] = patches['patches'].to(device)
        # patches['patches'] = transforms.Resize([512, 512])(img) #patches['patches'].to(device)
        # patches['scale_embedding'] = patches['scale_embedding'].to(device)
        gtcount = targets['gtcount']
        text_embed = (targets['text_embed']).to(torch.int64).to(device)
        clip_text_caption = (targets['caption']).to(torch.int64).to(device)
        gt_density = targets['density_map']
        with torch.no_grad():
            pred_box, vg_feature = (model_vg(img_vg, text_embed))
            pred_box = xywh2xyxy(pred_box * 640)
            box = pred_box
            p_size = 640
            patch_size = 128
            expand = 10
            for bs in range(img.shape[0]):
                x1, y1 = box[bs][0].int(), box[bs, 1].int()
                x2, y2 = box[bs, 2].int(), box[bs, 3].int()
                if x1 - expand < 0:
                    x1 = 0
                else:
                    x1 = x1 - expand
                if y1 - expand < 0:
                    y1 = 0
                else:
                    y1 = y1 - expand
                if x2 + expand >= p_size:
                    x2 = p_size - 1
                else:
                    x2 = x2 + expand
                if y2 + expand >= p_size:
                    y2 = p_size - 1
                else:
                    y2 = y2 + expand
                if bs == 0:
                    patch_input = transforms.Resize(size=(patch_size, patch_size))(
                        img_vg[bs, :, y1:y2, x1:x2].unsqueeze(dim=0))
                else:
                    patch_input = torch.cat((patch_input, transforms.Resize(size=(patch_size, patch_size))(
                        img_vg[bs, :, y1:y2, x1:x2].unsqueeze(dim=0))), dim=0)
                if bs == 1000:
                    b = img_vg[bs, :, y1:y2, x1:x2].cpu().detach().numpy()
                    plt.imsave('a.jpg', np.transpose((b - b.min()) / (b.max() - b.min()), (1, 2, 0)))

            # patches['patches'] = patch_input
            patch_input_clip = transforms.Resize((224, 224))(patch_input)
            corr, outputs_aux, outputs = model(img, patch_input, patch_input_clip, clip_text_caption, is_train=False)

        error = torch.abs(outputs.sum() - gtcount.item()).item()
        mae += error
        mse += error ** 2

        # read original image
        #file_name = dataset.data_list[idx][0]
        #file_path = image_path = dataset.data_dir + '/images_384_VarV2/' + file_name
        # read original image
        if dataset.data_list[idx][0] == 'H':   #for crowd datasets
            file_name = dataset.data_list[idx]
            file_path = file_name
        else:
            file_name = dataset.data_list[idx][0]
            file_path = image_path = dataset.data_dir + '/images_384_VarV2/' + file_name

        origin_img = Image.open(file_path).convert("RGB")
        origin_img = np.array(origin_img)
        h, w, _ = origin_img.shape

        cmap = plt.cm.get_cmap('jet')
        density_map = corr
        density_map = torch.nn.functional.interpolate(density_map, (h, w), mode='bilinear').squeeze(0).squeeze(
            0).unsqueeze(dim=2).cpu().numpy()
        gt_density = torch.nn.functional.interpolate(gt_density, (h, w), mode='bilinear').squeeze(0).squeeze(
            0).cpu().numpy()

        density = (((density_map - density_map.min()) / (
                    density_map.max() - density_map.min())))  # (1-(density_map / (density_map.max())).norm())

        # density[density > density.mean()*1.1] = 1
        # density[density <= density.mean()*1.1] = 0

        density = cmap(density[:, :, 0])[:, :, 0:3] * 255

        density_map = 0.7 * density + 0.3 * origin_img
        gt_density = cmap(gt_density / (gt_density.max()) + 1e-14) * 255.0
        gt_density = gt_density[:,:,0:3] * 0.5 + origin_img * 0.5

        fig = plt.figure(dpi=800)
        ax1 = fig.add_subplot(1,3,1)
        ax2 = fig.add_subplot(1,3,2)
        ax3 = fig.add_subplot(1, 3, 3)
        ax1.get_xaxis().set_visible(False)
        ax1.get_yaxis().set_visible(False)
        ax2.get_xaxis().set_visible(False)
        ax2.get_yaxis().set_visible(False)
        ax3.get_xaxis().set_visible(False)
        ax3.get_yaxis().set_visible(False)
        
        ax1.set_title(str(gtcount.item()))
        ax2.set_title(str(outputs.sum().item()))
        ax1.imshow(gt_density.astype(np.uint8))
        ax2.imshow(density_map.astype(np.uint8))
        ax3.imshow(origin_img.astype(np.uint8))

        
        save_path = os.path.join(visualization_dir, os.path.basename(file_name))
        plt.savefig(save_path)
        plt.close()
        
    mae = mae / len(data_loader)
    mse = mse / len(data_loader)
    mse = mse ** 0.5
    
    with open(os.path.join(output_dir, 'result.txt'), 'a') as f:
        f.write('MAE %.2f, MSE %.2f \n'%(mae, mse))
    print('MAE %.2f, MSE %.2f \n'%(mae, mse))

    return mae, mse


def Reg_Loss(output, target):
    # target是(x1,y1,x2,y2)
    sm_l1_loss = torch.nn.SmoothL1Loss(reduction='mean')

    loss_x1 = sm_l1_loss(output[:, 0], target[:, 0])
    loss_x2 = sm_l1_loss(output[:, 1], target[:, 1])
    loss_y1 = sm_l1_loss(output[:, 2], target[:, 2])
    loss_y2 = sm_l1_loss(output[:, 3], target[:, 3])

    return (loss_x1 + loss_x2 + loss_y1 + loss_y2)


def GIoU_Loss(boxes1, boxes2, size):
    '''
    cal GIOU of two boxes or batch boxes
    '''

    # ===========cal IOU=============#
    # cal Intersection
    bs = boxes1.size(0)
    boxes1 = torch.cat([boxes1[:, :2] - (boxes1[:, 2:] / 2), boxes1[:, :2] + (boxes1[:, 2:] / 2)], dim=1)
    boxes1 = torch.clamp(boxes1, min=0, max=size)
    max_xy = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    min_xy = torch.max(boxes1[:, :2], boxes2[:, :2])

    # max_xy = torch.min(boxes1[:, 2:].unsqueeze(1).expand(bs, bs, 2),
    #                    boxes2[:, 2:].unsqueeze(0).expand(bs, bs, 2))
    # min_xy = torch.max(boxes1[:, :2].unsqueeze(1).expand(bs, bs, 2),
    #                    boxes2[:, :2].unsqueeze(0).expand(bs, bs, 2))
    inter = torch.clamp((max_xy - min_xy), min=0)  # 确保tensor的下限是0
    inter = inter[:, 0] * inter[:, 1]
    # 分别计算boxes1和boxes2的像素面积
    boxes1Area = ((boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1]))
    boxes2Area = ((boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1]))

    union_area = boxes1Area + boxes2Area - inter + 1e-7
    ious = inter / union_area

    # ===========cal enclose area for GIOU=============#
    enclose_left_up = torch.min(boxes1[:, :2], boxes2[:, :2])
    enclose_right_down = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    enclose = torch.clamp((enclose_right_down - enclose_left_up), min=0)
    enclose_area = enclose[:, 0] * enclose[:, 1] + 1e-7

    # cal GIOU
    gious = ious - 1.0 * (enclose_area - union_area) / enclose_area  # GIOU的值在[-1,1]，越接近1越好

    # GIOU Loss
    giou_loss = ((1 - gious).sum()) / bs

    return giou_loss
"""
chu le agent zhi wai de quan bu + (pan, pan)(ms, ms) & gong xiang can shu + task_loss fen liang duan

"""
import os
import kornia
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import utils
from data_RGB_potsdam import get_training_data, get_test_data
from warmup_scheduler import GradualWarmupScheduler
from tqdm import tqdm
import torch.utils.data
from utils.dice import *
import warnings
from utils.MEF_SSIM_loss import th_SSIM_LOSS,Y_Upper
from Evaluator import *
from model import Net  # NEW Down

import numpy as np
import matplotlib.pyplot as plt
import torch


def show_img(img):
    """
    显示形状为 (3, 320, 320) 的图像

    参数:
    img: 可以是 numpy array 或 PyTorch Tensor
    """
    # 如果是 PyTorch Tensor，转换为 numpy
    if isinstance(img, torch.Tensor):
        if img.requires_grad:
            img = img.detach().cpu().numpy()
        else:
            img = img.cpu().numpy()

    # 确保是 numpy 数组
    img = np.asarray(img)

    # 检查形状
    if img.shape != (3, 320, 320):
        raise ValueError(f"Expected shape (3, 320, 320), got {img.shape}")

    # 转换维度: (C, H, W) -> (H, W, C)
    img_display = img.transpose(1, 2, 0)

    # 显示图像
    plt.figure(figsize=(5, 5))
    plt.imshow(img_display)
    plt.axis('off')
    plt.title('3×320×320 Image Display')
    plt.show()
def rgb_to_ycbcr(img):
    ycbcr = kornia.color.rgb_to_ycbcr(img)
    return ycbcr
# 忽略特定警告
warnings.filterwarnings("ignore", category=UserWarning)
def rgb_to_ycbcr(img):
    ycbcr = kornia.color.rgb_to_ycbcr(img)
    return ycbcr
def evaluation_one(ir_name, vi_name, f_name):
    ir = image_read_cv2(ir_name, 'GRAY')
    vi = image_read_cv2(vi_name, 'GRAY')
    fi = image_read_cv2(f_name, 'GRAY')
    EN = Evaluator.EN(fi)
    SD = Evaluator.SD(fi)
    SF = Evaluator.SF(fi)
    AG = Evaluator.AG(fi)
    SCD = Evaluator.SCD(fi, ir, vi)
    VIFF = Evaluator.VIFF(fi, ir, vi)
    return EN, SD, SF, AG, SCD, VIFF
# start_time = dt.datetime.now().strftime('%F %T')
# print("程序开始运行时间：" + start_time)

os.environ['CUDA_VISIBLE_DEVICES'] = '2'  # 指定使用哪块GPU运行以下程序‘0’代表第一块，‘1’代表第二块
NUM_EPOCHS = 50
BATCH_SIZE = 2
LR_INITIAL = 2e-5
LR_MIN = 1e-6
save_module_path = './checkpoints/potsdam/models/model_potsdam.pkl'  # dt_rank = 16
load_module_path = './checkpoints/potsdam/models/potsdam.pkl'
data = 'potsdam'
model_dir = os.path.join('./checkpoints', data, 'models')  # './checkpoints/potsdam/models'
train_dir = os.path.join('./dataset/train/', data)

model = Net(6)
# model = torch.load(load_module_path)
model.cuda()


optimizer = optim.Adam(model.parameters(), lr=LR_INITIAL, betas=(0.9, 0.999), eps=1e-8)
warmup_epochs = 3
scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_EPOCHS - warmup_epochs,
                                                        eta_min=LR_MIN)
scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs, after_scheduler=scheduler_cosine)
scheduler.step()

train_dataset = get_training_data(train_dir)
print(f"训练数据路径: {train_dir}")
print(f"路径是否存在: {os.path.exists(train_dir)}")
print(f"路径内容: {os.listdir(train_dir)}")
print(f"数据集长度: {len(train_dataset)}")
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=6,drop_last=True, pin_memory=True)  # drop_last=False
print('===> Loading datasets')
img_dir_test = os.path.join('./dataset/test/', data)
test_dataset = get_test_data(img_dir_test)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=6, drop_last=False,pin_memory=True)
result_dir = os.path.join('./results/', data)
eva_dir = os.path.join('./eva/', data)

l1_criterion = nn.L1Loss()
CE_criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')
Dice_criterion = DiceLoss(smooth=0.05, ignore_index=255)

for epoch in range(NUM_EPOCHS):
    valid_batch = iter(test_loader)  # 验证集迭代器
    for step, data in enumerate(tqdm(train_loader), 0):
        model.train()
        target_ir = data[0].cuda()
        input_ir = data[1].cuda()
        target_rgb = data[2].cuda()
        input_rgb = data[3].cuda()
        target_seg = data[4].cuda()

        input_ycbcr = rgb_to_ycbcr(input_rgb)
        target = Y_Upper(target_ir[:, :1, :, :], input_ycbcr[:, :1, :, :], 1.7).cuda()
        # zero_grad
        for param in model.parameters():
            param.grad = None

        res_ir, res_y, res_rec_ir, res_rec_y, res_seg, _, loss_inter, loss_seg, RL = model(input_ir[:, :1, :, :], input_ycbcr[:, :1, :, :], target_seg, 0)

        res_ycbcr = torch.cat((torch.clamp(res_y, 0, 1), input_ycbcr[:, 1:2, :, :], input_ycbcr[:, 2:, :, :]),dim=1)
        res_rgb = kornia.color.ycbcr_to_rgb(res_ycbcr)
        res_rec_ycbcr = torch.cat((torch.clamp(res_rec_y, 0, 1), input_ycbcr[:, 1:2, :, :], input_ycbcr[:, 2:, :, :]),dim=1)
        res_rec_rgb = kornia.color.ycbcr_to_rgb(res_rec_ycbcr)

        loss_ir = l1_criterion(res_ir, target_ir[:, :1, :, :]) + th_SSIM_LOSS(target, res_ir)
        loss_rgb = l1_criterion(res_rgb, target_rgb) + th_SSIM_LOSS(target, res_y)
        loss_rec_ir = l1_criterion(res_rec_ir, target_ir[:, :1, :, :]) + th_SSIM_LOSS(target, res_rec_ir)
        loss_rec_rgb = l1_criterion(res_rec_rgb, target_rgb) + th_SSIM_LOSS(target, res_rec_y)

        loss = loss_ir + loss_rgb + loss_rec_ir + loss_rec_rgb + loss_seg + loss_inter + RL

        optimizer.zero_grad()
        loss.backward()

        grad = []
        for param in model.parameters():
            if param.grad is not None:
                grad.append(param.grad.norm().item())
        gr = torch.tensor(grad).mean().item()

        optimizer.step()

    scheduler.step()

torch.save(model, save_module_path)

model.eval()
EN_list, SD_list, SF_list, AG_list = [], [], [], []
SCD_list, VIFF_list = [], []
for ii, data_test in enumerate(tqdm(test_loader), 0):
    torch.cuda.ipc_collect()
    inp_ir = data_test[0].cuda()
    inp_rgb = data_test[1].cuda()
    filenames = data_test[2]
    inp_ycbcr = rgb_to_ycbcr(inp_rgb)

    fus = model(inp_ir[:, :1, :, :], inp_ycbcr[:, :1, :, :], inp_ir[:, :1, :, :], 1)
    fus = torch.clamp(fus, 0, 1)
    fus_ycbcr = torch.cat((torch.clamp(fus, 0, 1), inp_ycbcr[:, 1:2, :, :], inp_ycbcr[:, 2:, :, :]), dim=1)
    fus_rgb = kornia.color.ycbcr_to_rgb(fus_ycbcr)

    ones = torch.ones_like(fus_rgb)
    zeros = torch.zeros_like(fus_rgb)
    fus_rgb = torch.where(fus_rgb > ones, ones, fus_rgb)
    fus_rgb = torch.where(fus_rgb < zeros, zeros, fus_rgb)

    fus_rgb = fus_rgb.permute(0, 2, 3, 1).cpu().detach().numpy()  # BCHW -> BHWC
    fus_rgb = (fus_rgb - np.min(fus_rgb)) / (np.max(fus_rgb) - np.min(fus_rgb))
    fus_rgb = np.uint8(255.0 * fus_rgb)

    for batch in range(len(fus)):
        fus_img = fus_rgb[batch]
        fusion_path = os.path.join(result_dir, filenames[batch] + '.png')
        # 保存融合图像
        utils.save_img(fusion_path, fus_img)

        # 读取IR、RGB图像
        ir_path = os.path.join(img_dir_test, 'ir', filenames[batch] + '.png')
        rgb_path = os.path.join(img_dir_test, 'rgb', filenames[batch] + '.png')

        EN, SD, SF, AG, SCD, VIFF = evaluation_one(ir_path, rgb_path, fusion_path)
        EN_list.append(EN)
        SD_list.append(SD)
        SF_list.append(SF)
        AG_list.append(AG)
        SCD_list.append(SCD)
        VIFF_list.append(VIFF)
# print(f"=== Average Fusion Metrics on {data} ===")
print(f"EN:   {np.mean(EN_list):.4f}")
print(f"SD:   {np.mean(SD_list):.4f}")
print(f"SF:   {np.mean(SF_list):.4f}")
print(f"AG:   {np.mean(AG_list):.4f}")
print(f"SCD:  {np.mean(SCD_list):.4f}")
print(f"VIFF: {np.mean(VIFF_list):.4f}")

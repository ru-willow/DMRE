import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
# import spectral
import torch, math
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.io import loadmat, savemat
import random
from collections import deque
from time import time
import h5py

class MSNet(nn.Module):
    def __init__(self, channel_hsi):
        super(MSNet, self).__init__()
        self.conv1 = nn.Conv2d(channel_hsi, 128, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(128)

        self.conv2 = nn.Conv2d(128, 256, 3, 2, padding=1)
        self.bn2 = nn.BatchNorm2d(256)

        self.conv3 = nn.Conv2d(256, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return x
        # return x

class MS(nn.Module):
    def __init__(self, channel_hsi):
        super(MS, self).__init__()
        self.conv1 = nn.Conv2d(channel_hsi, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, 3, 2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return x

class PAN(nn.Module):
    def __init__(self, channel_msi):
        super(PAN, self).__init__()
        self.conv1 = nn.Conv2d(channel_msi, 64, 3, 2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # self.conv2 = nn.Conv2d(128, 128, 3)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # self.conv3 = nn.Conv2d(128, 128, 3)
        self.conv3 = nn.Conv2d(128, 64, 3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return x

        # return x

class PANNet(nn.Module):
    def __init__(self, channel_msi):
        super(PANNet, self).__init__()
        self.conv1 = nn.Conv2d(channel_msi, 128, 3, 2, padding=1)
        self.bn1 = nn.BatchNorm2d(128)

        # self.conv2 = nn.Conv2d(128, 128, 3)
        self.conv2 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(256)

        # self.conv3 = nn.Conv2d(128, 128, 3)
        self.conv3 = nn.Conv2d(256, 128, 3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return x

        # return x

class LayerNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.eps = eps
        self.a_2 = nn.Parameter(torch.ones(size))
        self.b_2 = nn.Parameter(torch.zeros(size))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

class Dropout(nn.Module):
    def __init__(self):
        super(Dropout, self).__init__()

    def forward(self, x):
        out = F.dropout(x, p = 0.2, training=self.training)
        return out


class Net(nn.Module):
    def __init__(self, channel_hsi, channel_msi, class_num):
        super(Net, self).__init__()

        self.featnet_ms = MS(channel_hsi)
        self.featnet_pan = PAN(channel_msi)

        self.featnet1 = MSNet(channel_hsi)
        self.featnet2 = PANNet(channel_msi)
        self.proj_norm = LayerNorm(64)
        self.fc1 = nn.Linear(8 * 8 * 128, 64)
        self.fc1_2 = nn.Linear(8 * 8 * 64, 64)
        self.fc1_3 = nn.Linear(8 * 8 * 64, 64)
        self.fc2 = nn.Linear(64, class_num)
        self.fc2_2 = nn.Linear(64, class_num)
        self.fc2_3 = nn.Linear(64, class_num)
        self.dropout = nn.Dropout()

    def forward(self, x, y):
        # Pre-process Image Feature
        hsi_feat = self.featnet1(x)
        lidar_feat = self.featnet2(y)

        feature_ms = self.featnet_ms(x)
        featnet_pan = self.featnet_pan(y)
        feature_ms = feature_ms.contiguous().view(feature_ms.size(0), -1)
        featnet_pan = featnet_pan.contiguous().view(featnet_pan.size(0), -1)

        x1 = hsi_feat.contiguous().view(hsi_feat.size(0), -1)
        y1 = lidar_feat.contiguous().view(lidar_feat.size(0), -1)
        branch_fusion = x1 + y1
        branch_fusion = F.relu(self.proj_norm(self.fc1(branch_fusion)))
        branch_ms = F.relu(self.proj_norm(self.fc1_2(feature_ms)))
        branch_pan = F.relu(self.proj_norm(self.fc1_3(featnet_pan)))

        branch_fusion = self.dropout(branch_fusion)
        branch_ms = self.dropout(branch_ms)
        branch_pan = self.dropout(branch_pan)

        branch_fusion = self.fc2(branch_fusion)
        branch_ms = self.fc2_2(branch_ms)
        branch_pan = self.fc2_3(branch_pan)
        return branch_fusion, branch_ms, branch_pan

    def xcorr_depthwise11(self, x, kernel):
        batch = kernel.size(0)
        channel = kernel.size(1)
        x = x.view(1, batch * channel, x.size(2), x.size(3))
        kernel = kernel.view(batch, channel, kernel.size(2), kernel.size(3))
        out = F.conv2d(x, kernel, groups=1)
        out = out.view(batch, 1, out.size(2), out.size(3))
        return out

    def xcorr_depthwise(self, x, kernel):
        batch = kernel.size(0)
        channel = kernel.size(1)
        x = x.view(1, batch * channel, x.size(2), x.size(3))
        kernel = kernel.view(batch * channel, 1, kernel.size(2), kernel.size(3))
        out = F.conv2d(x, kernel, groups=batch * channel)
        out = out.view(batch, channel, out.size(2), out.size(3))
        return out



class FeatureExtractorA(nn.Module):
    def forward(self, x):
        return torch.randn(x.size(0), 128)

class FeatureExtractorB(nn.Module):
    def forward(self, x):
        return torch.randn(x.size(0), 128)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(128, 10)  # 10分类任务

    def forward(self, x):
        return self.fc(x)


def compute_reward(fused_feat, label):
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(fused_feat, label)
    reward = -loss  # 越小损失越大奖励
    return reward

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:

            padding = kernel_size // 2
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)

class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, my_stride):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=3, stride=my_stride, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x):
        return self.main(x) + x

class FusionAgent(nn.Module):
    def __init__(self, action_dim=3, action_bound=0.1, Loss_ratio=10):
        super().__init__()
        self.action_bound = action_bound
        self.Loss_ratio = Loss_ratio
        self.base_alpha = 1 / 3
        self.base_beta = 1 / 3
        self.base_gamma = 1 / 3

        self.act_state = True
        self.fusion_state = True
        self.ms_state = False
        self.pan_state = False
        self.worst_state = 2

        self.fore_loss = None
        self.fore_loss_fuison = None
        self.fore_loss_ms = None
        self.fore_loss_pan = None

        self.reward_history = deque(maxlen=20)
        self.reward_fusion_history = deque(maxlen=20)
        self.reward_ms_history = deque(maxlen=20)
        self.reward_pan_history = deque(maxlen=20)

        self.loss_fusion_history = deque(maxlen=20)
        self.loss_ms_history = deque(maxlen=20)
        self.loss_pan_history = deque(maxlen=20)

        self.Ideal_threshold = 100


        self.actor = nn.Sequential(
            BasicConv(128*3, 128, kernel_size=3, stride=1, relu=True),  # b,128*3,80,80 -> b,128,80,80
            BasicConv(128, 256, kernel_size=3, stride=2, relu=True),  # b,128,80,80 -> b,256,40,40
            BasicConv(256, 512, kernel_size=3, stride=2, relu=True),  # b,256,40,40 -> b,512,20,20
            BasicConv(512, 1024, kernel_size=3, stride=2, relu=True),  # b,512,20,20 -> b,1024,10,10
            BasicConv(1024, 1024, kernel_size=3, stride=2, relu=True),  # b,1024,10,10 -> b,1024,5,5
            BasicConv(1024, 1024, kernel_size=3, stride=1, relu=True)  # b,1024,5,5 -> b,1024,5,5
            )

        self.actor2 = nn.Sequential(
            nn.Linear(1024*5*5, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
            nn.Tanh(),
        )

    def forward(self, state):
        temp = self.actor(state).reshape(-1,1024*5*5)
        delta = self.actor2(temp) * self.action_bound

        weights = torch.softmax(delta, dim=1)

        base = torch.tensor([self.base_alpha, self.base_beta, self.base_gamma],
                            dtype=weights.dtype, device=weights.device)
        if self.act_state:
            combined = base + weights * 0.5
        else:
            combined = base + weights * 2
        combined = combined / (combined.sum(dim=1, keepdim=True) + 1e-6)
        combined = torch.clamp(combined, 0, 1)

        if self.fusion_state and self.worst_state == 1:
            alpha = combined[:, 0]
            beta = 0.1 * combined[:, 1]  # b,3
            gamma = 0.5 * combined[:, 2]
        elif self.fusion_state and self.worst_state == 2:
            alpha = combined[:, 0]
            beta = 0.5 * combined[:, 1]
            gamma = 0.1 * combined[:, 2]
        elif self.ms_state and self.worst_state == 0:
            alpha = 0.1 * combined[:, 0]
            beta = combined[:, 1]
            gamma = 0.5 * combined[:, 2]
        elif self.ms_state and self.worst_state == 2:
            alpha = 0.5 * combined[:, 0]
            beta = combined[:, 1]
            gamma = 0.1 * combined[:, 2]
        elif self.pan_state and self.worst_state == 0:
            alpha = 0.1 * combined[:, 0]
            beta = 0.5 * combined[:, 1]
            gamma = combined[:, 2]
        elif self.pan_state and self.worst_state == 1:
            alpha = 0.5 * combined[:, 0]
            beta = 0.1 * combined[:, 1]
            gamma = combined[:, 2]
        else:
            alpha = combined[:, 0]
            beta = combined[:, 1]
            gamma = combined[:, 2]

        return alpha, beta, gamma

    def update(self, fore_alpha, fore_beta, fore_gamma, fore_loss, fore_reward,
               fore_loss_fuison, fore_loss_ms, fore_loss_pan, tau=0.05):
        self.fore_loss = fore_loss
        self.fore_loss_fuison = fore_loss_fuison
        self.fore_loss_ms = fore_loss_ms
        self.fore_loss_pan = fore_loss_pan

        self.base_alpha = (1 - tau) * self.base_alpha + tau * fore_alpha.detach().mean().item()
        self.base_beta = (1 - tau) * self.base_beta + tau * fore_beta.detach().mean().item()
        self.base_gamma = (1 - tau) * self.base_gamma + tau * fore_gamma.detach().mean().item()

    def mean_reward(self):
        if len(self.reward_history) == 0:
            return 0
        return sum(self.reward_history) / len(self.reward_history)

    def mean_sub_reward(self, hist):
        if len(hist) == 0:
            return 0
        return sum(hist) / len(hist)

    def mean_loss(self, loss_hist):
        if len(loss_hist) == 0:
            return float('inf')
        return sum(loss_hist) / len(loss_hist)

    def update_worst_state_by_avg_loss(self):
        avg_fusion_loss = self.mean_loss(self.loss_fusion_history)
        avg_ms_loss = self.mean_loss(self.loss_ms_history)
        avg_pan_loss = self.mean_loss(self.loss_pan_history)

        min_loss = min(avg_fusion_loss, avg_ms_loss, avg_pan_loss)
        if min_loss == avg_fusion_loss:
            self.fusion_state = True
            self.ms_state = False
            self.pan_state = False
            self.worst_state = 1 if avg_ms_loss > avg_pan_loss else 2
        elif min_loss == avg_ms_loss:
            self.fusion_state = False
            self.ms_state = True
            self.pan_state = False
            self.worst_state = 0 if avg_fusion_loss > avg_pan_loss else 2
        elif min_loss == avg_pan_loss:
            self.fusion_state = False
            self.ms_state = False
            self.pan_state = True
            self.worst_state = 1 if avg_ms_loss > avg_fusion_loss else 0
        else:
            self.fusion_state = False
            self.ms_state = False
            self.pan_state = False

    def cal_reward(self, now_loss, now_loss_fuison, now_loss_ms, now_loss_pan):
        epsilon = 1e-6
        reward = 0
        reward_fusion = 0
        reward_ms = 0
        reward_pan = 0
        if self.fore_loss is None:
            self.fore_loss = now_loss
            self.fore_loss_fuison = now_loss_fuison
            self.fore_loss_ms = now_loss_ms
            self.fore_loss_pan = now_loss_pan
            self.act_state = True
            reward = 1
        else:
            loss_scalar = now_loss
            loss_fusion = now_loss_fuison
            loss_ms = now_loss_ms
            loss_pan = now_loss_pan

            Is_pan_optimized = loss_pan < self.fore_loss_pan
            Is_ms_optimized = loss_ms < self.fore_loss_ms
            Is_fusion_optimized = loss_fusion < self.fore_loss_fuison

            if Is_fusion_optimized or Is_ms_optimized or Is_pan_optimized:
                reward += 1

                if min(loss_ms, loss_fusion, loss_pan) == loss_fusion:
                    # self.fusion_state = True
                    # self.ms_state = False
                    # self.pan_state = False
                    reward_fusion += 0.1
                    # self.worst_state = 1 if loss_ms > loss_pan else 2
                elif min(loss_ms, loss_fusion, loss_pan) == loss_pan:
                    # self.fusion_state = False
                    # self.ms_state = False
                    # self.pan_state = True
                    reward_pan += 0.1
                    # self.worst_state = 1 if loss_ms > loss_fusion else 0
                else:
                    # self.fusion_state = False
                    # self.ms_state = True
                    # self.pan_state = False
                    reward_ms += 0.1
                    # self.worst_state = 2 if loss_pan > loss_fusion else 0

                reward_fusion += 1 if Is_fusion_optimized else -1
                reward_ms += 1 if Is_ms_optimized else -1
                reward_pan += 1 if Is_pan_optimized else -1
            else:
                # self.fusion_state = False
                # self.ms_state = False
                # self.pan_state = False
                reward_fusion -= 1
                reward_ms -= 1
                reward_pan -= 1
                reward -= 1

            if loss_scalar < self.fore_loss:
                self.act_state = True
                reward += 1
            else:
                self.act_state = False
                reward -= 1

        # 存入历史
        self.loss_fusion_history.append(now_loss_fuison)
        self.loss_ms_history.append(now_loss_ms)
        self.loss_pan_history.append(now_loss_pan)
        self.update_worst_state_by_avg_loss()

        self.reward_history.append(reward)
        self.reward_fusion_history.append(reward_fusion)
        self.reward_ms_history.append(reward_ms)
        self.reward_pan_history.append(reward_pan)

        if self.mean_reward() > self.Ideal_threshold:
            self.action_bound = max(min(self.action_bound * 0.95, 0.2), 0.01)
        else:
            self.action_bound = 0.1

        avg_fusion = self.mean_sub_reward(self.reward_fusion_history)
        avg_ms = self.mean_sub_reward(self.reward_ms_history)
        avg_pan = self.mean_sub_reward(self.reward_pan_history)
        overall_reward = self.mean_reward() + (avg_fusion + avg_ms + avg_pan) / 3

        all_reward = self.Loss_ratio / (overall_reward + epsilon)
        return overall_reward, all_reward

class ReplayBuffer:
    def __init__(self, max_size=10000):
        self.buffer = []
        self.max_size = max_size

    def add(self, state, action, reward, next_state):
        self.buffer.append((state, action, reward, next_state))
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states = zip(*samples)

        return (
            torch.stack(states).cuda(),
            torch.stack(actions).cuda(),
            torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).cuda(),
            torch.stack(next_states).cuda()
        )


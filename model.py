import os
import sys
sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.dirname(os.getcwd())))
import torch.nn.functional as F
from copy import deepcopy
from Agent import FusionAgent, compute_reward, ReplayBuffer
import torch.nn as nn
import torch
import math
from mamba_ssm.ops.selective_scan_interface import SelectiveScanFn, selective_scan_fn
import numpy as np
import kornia
from utils.dice import *
from torch.nn import init, Sequential

device = torch.device("cuda:3")

class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)

def _get_interleave(n):
    def _get_interleave_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio ** i for i in range(n)]

    if math.log2(n).is_integer():
        return _get_interleave_power_of_2(n)
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(n))
        return (
                _get_interleave_power_of_2(closest_power_of_2)
                + _get_interleave(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
        )

def Select_Head(input, h, hidden_dim, num_heads=16, k=8):
    seq_len = h * h
    head_dim = hidden_dim // num_heads

    src_tensor = input.clone()

    input = input.view(-1, seq_len, num_heads, head_dim)  # [2, 400, 16, 16]
    tensor = input.transpose(1, 2)  # [2, 16, 400, 16]

    # Step 2: 自注意力得分 Q @ K.T
    attn_scores = torch.matmul(tensor, tensor.transpose(-2, -1))  # [2, 16, 400, 400]

    # Step 3: 应用上三角掩码（因果掩码）
    indices = np.arange(seq_len)
    mask = -np.abs(indices[:, None] - indices)
    mask = torch.from_numpy(mask)
    mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, 400, 400]
    mask = mask.to(attn_scores.device)
    attn_scores = attn_scores + mask  # [2, 16, 400, 400]

    lower_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=attn_scores.device))
    lower_mask = lower_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, seq]
    masked_abs = attn_scores.abs().where(lower_mask, torch.tensor(float('-inf'), device=attn_scores.device))
    max_abs_lower = masked_abs.amax(dim=[-1, -2])
    # max_abs_lower = max_abs_lower.to(attn_scores.device)
    slopes = torch.Tensor(_get_interleave(num_heads))  # 计算斜率
    slopes = slopes.to(attn_scores.device)
    scores = max_abs_lower / slopes  # [batch, num_head]，自动广播 slopes

    # 获取 top-k 得分的索引（在 num_head 维度上）
    _, topk_indices = torch.topk(scores, k=k, dim=-1)  # [batch, k]

    # -----------------------------
    # Step 3: 从 tensor 中提取对应 head 的参数
    # -----------------------------
    # 将 tensor  reshape 成 [batch, seqlen, num_head, head_dim]
    tensor_reshaped = src_tensor.view(-1, seq_len, num_heads, head_dim)  # [2, 400, 16, 16]

    # 使用 gather 在 num_head 维度上选择 topk head
    # 扩展索引到 [batch, seqlen, k, head_dim]
    topk_indices_expanded = topk_indices.unsqueeze(1).unsqueeze(-1)  # [batch, 1, k, 1]
    topk_indices_expanded = topk_indices_expanded.expand(-1, seq_len, k, head_dim)

    # gather 提取对应 head 的数据
    selected_heads = torch.gather(tensor_reshaped, dim=2, index=topk_indices_expanded)  # [batch, seqlen, k, head_dim]

    # -----------------------------
    # Step 4: 拼接成新的 H' = k * head_dim
    # -----------------------------
    # 合并 head 和 head_dim 维度
    result = selected_heads.reshape(-1, seq_len, k * head_dim)  # [batch, seqlen, 128]
    result = result.reshape(-1, h, h, k * head_dim)

    return result

class mamba_init:
    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        # dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        # S4D real initialization
        A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).view(1, -1).repeat(d_inner, 1).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 0:
            A_log = A_log[None].repeat(copies, 1, 1).contiguous()
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = D[None].repeat(copies, 1).contiguous()
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    @classmethod
    def init_dt_A_D(cls, d_state, dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, k_group=4):
        # dt proj ============================
        dt_projs = [
            cls.dt_init(dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor)
            for _ in range(k_group)
        ]
        dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_projs], dim=0))  # (K, inner, rank)
        dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_projs], dim=0))  # (K, inner)
        del dt_projs

        # A, D =======================================
        A_logs = cls.A_log_init(d_state, d_inner, copies=k_group, merge=True)  # (K * D, N)
        Ds = cls.D_init(d_inner, copies=k_group, merge=True)  # (K * D)
        return A_logs, Ds, dt_projs_weight, dt_projs_bias

class MAMBA(nn.Module):
    def __init__(self, d_model, d_state=24, d_conv=3, expand=1, dt_rank='auto', bias=False, device=None, dtype=None, ):
        super(MAMBA, self).__init__()
        self.d_model = int(d_model)
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.d_model * self.expand)
        self.d_conv = d_conv
        self.dt_rank = 24
        # new
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.act = nn.SiLU()
        self.conv2d = nn.Conv2d(in_channels=self.d_model * expand, out_channels=self.d_model * expand, groups=self.d_model * expand, bias=True,
                                kernel_size=d_conv, padding=(d_conv - 1) // 2)

        self.x_proj_1 = [
            nn.Linear(int(self.d_inner/4), int((self.dt_rank+self.d_state*2)/4), bias=False)
            for _ in range(4)
        ]
        self.x_proj_weight_1 = nn.Parameter(torch.stack([t.weight for t in self.x_proj_1], dim=0))
        del self.x_proj_1

        self.x_proj_2 = [
            nn.Linear(int(self.d_inner/4), int((self.dt_rank+self.d_state*2)/4), bias=False)
            for _ in range(4)
        ]
        self.x_proj_weight_2 = nn.Parameter(torch.stack([t.weight for t in self.x_proj_2], dim=0))
        del self.x_proj_2

        self.x_proj_3 = [
            nn.Linear(int(self.d_inner/4), int((self.dt_rank+self.d_state*2)/4), bias=False)
            for _ in range(4)
        ]
        self.x_proj_weight_3 = nn.Parameter(torch.stack([t.weight for t in self.x_proj_3], dim=0))
        del self.x_proj_3

        self.x_proj_4 = [
            nn.Linear(int(self.d_inner/4), int((self.dt_rank+self.d_state*2)/4), bias=False)
            for _ in range(4)
        ]
        self.x_proj_weight_4 = nn.Parameter(torch.stack([t.weight for t in self.x_proj_4], dim=0))
        del self.x_proj_4


        self.A_logs1, self.Ds1, self.dt_projs_weight1, self.dt_projs_bias1 = mamba_init.init_dt_A_D(
            int(d_state/4), 6, int(self.d_inner/4), dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
            dt_init_floor=1e-4, k_group=4,
        )
        self.A_logs2, self.Ds2, self.dt_projs_weight2, self.dt_projs_bias2 = mamba_init.init_dt_A_D(
            int(d_state/4), 6, int(self.d_inner/4), dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
            dt_init_floor=1e-4, k_group=4,
        )
        self.A_logs3, self.Ds3, self.dt_projs_weight3, self.dt_projs_bias3 = mamba_init.init_dt_A_D(
            int(d_state/4), 6, int(self.d_inner/4), dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
            dt_init_floor=1e-4, k_group=4,
        )
        self.A_logs4, self.Ds4, self.dt_projs_weight4, self.dt_projs_bias4 = mamba_init.init_dt_A_D(
            int(d_state/4), 6, int(self.d_inner/4), dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
            dt_init_floor=1e-4, k_group=4,
        )

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def forward(self, x):  # b,20,20,256 - b,400,256 - b,

        b, p, q, d = x.shape
        x_ = self.in_proj(x)
        x, z = x_.chunk(2, dim=-1)
        z = self.act(z)

        x = x.permute(0, 3, 1, 2).contiguous()

        x = self.conv2d(x)  # B,256,8,8
        # print(x.shape)
        x = self.act(x)
        x_proj_bias = getattr(self, "x_proj_bias", None)

        R, N = int(self.dt_rank/4), int(self.d_state/4)  # 除head数

        x_hwwh = torch.stack([x.view(b, self.d_inner, p*q), torch.transpose(x, dim0=2, dim1=3).contiguous().view(b, self.d_inner, p*q)],
                             dim=1).view(b, 2, self.d_inner, p*q)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # b,k,d,l

        xs1, xs2, xs3, xs4 = xs.chunk(4, dim=2)  # 沿着D维度分成4份  (b,4,64,64)

        x_dbl_1 = torch.einsum("b k d l, k c d -> b k c l", xs1, self.x_proj_weight_1)
        x_dbl_2 = torch.einsum("b k d l, k c d -> b k c l", xs2, self.x_proj_weight_2)
        x_dbl_3 = torch.einsum("b k d l, k c d -> b k c l", xs3, self.x_proj_weight_3)
        x_dbl_4 = torch.einsum("b k d l, k c d -> b k c l", xs4, self.x_proj_weight_4)

        # x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        dts1, Bs1, Cs1 = torch.split(x_dbl_1, [R, N, N], dim=2)
        dts2, Bs2, Cs2 = torch.split(x_dbl_2, [R, N, N], dim=2)
        dts3, Bs3, Cs3 = torch.split(x_dbl_3, [R, N, N], dim=2)
        dts4, Bs4, Cs4 = torch.split(x_dbl_4, [R, N, N], dim=2)

        dts1 = torch.einsum("b k r l, k d r -> b k d l", dts1, self.dt_projs_weight1)
        dts2 = torch.einsum("b k r l, k d r -> b k d l", dts2, self.dt_projs_weight2)
        dts3 = torch.einsum("b k r l, k d r -> b k d l", dts3, self.dt_projs_weight3)
        dts4 = torch.einsum("b k r l, k d r -> b k d l", dts4, self.dt_projs_weight4)

        xs1 = xs1.contiguous().view(b, int(self.d_inner/4) * 4, p*q)  # (b, k * d, l)  # *4是因为:四种扫描方式
        xs2 = xs2.contiguous().view(b, int(self.d_inner/4) * 4, p*q)  # (b, k * d, l)
        xs3 = xs3.contiguous().view(b, int(self.d_inner/4) * 4, p*q)  # (b, k * d, l)
        xs4 = xs4.contiguous().view(b, int(self.d_inner/4) * 4, p*q)  # (b, k * d, l)

        dts1 = dts1.contiguous().view(b, -1, p*q)  # (b, k * d, l)
        dts2 = dts2.contiguous().view(b, -1, p*q)  # (b, k * d, l)
        dts3 = dts3.contiguous().view(b, -1, p*q)  # (b, k * d, l)
        dts4 = dts4.contiguous().view(b, -1, p*q)  # (b, k * d, l)

        Bs1 = Bs1.contiguous()  # (b, k, d_state, l)
        Cs1 = Cs1.contiguous()  # (b, k, d_state, l)
        As1 = -self.A_logs1.float().exp()  # (k * d, d_state)
        Ds1 = self.Ds1.float()  # (k * d)
        Bs2 = Bs2.contiguous()  # (b, k, d_state, l)
        Cs2 = Cs2.contiguous()  # (b, k, d_state, l)
        As2 = -self.A_logs2.float().exp()  # (k * d, d_state)
        Ds2 = self.Ds2.float()  # (k * d)
        Bs3 = Bs3.contiguous()  # (b, k, d_state, l)
        Cs3 = Cs3.contiguous()  # (b, k, d_state, l)
        As3 = -self.A_logs3.float().exp()  # (k * d, d_state)
        Ds3 = self.Ds3.float()  # (k * d)
        Bs4 = Bs4.contiguous()  # (b, k, d_state, l)
        Cs4 = Cs4.contiguous()  # (b, k, d_state, l)
        As4 = -self.A_logs4.float().exp()  # (k * d, d_state)
        Ds4 = self.Ds4.float()  # (k * d)

        dt_projs_bias1 = self.dt_projs_bias1.float().view(-1)  # (k * d)
        dt_projs_bias2 = self.dt_projs_bias2.float().view(-1)  # (k * d)
        dt_projs_bias3 = self.dt_projs_bias3.float().view(-1)  # (k * d)
        dt_projs_bias4 = self.dt_projs_bias4.float().view(-1)  # (k * d)

        out_y1 = []
        out_y2 = []
        out_y3 = []
        out_y4 = []

        for i in range(4):
            yi1 = selective_scan_fn(
                xs1.view(b, 4, -1, p*q)[:, i], dts1.view(b, 4, -1, p*q)[:, i],
                As1.view(4, -1, N)[i], Bs1[:, i].unsqueeze(1), Cs1[:, i].unsqueeze(1), Ds1.view(4, -1)[i],
                delta_bias=dt_projs_bias1.view(4, -1)[i],
                delta_softplus=True,
            ).view(b, -1, p*q)
            out_y1.append(yi1)
        out_y1 = torch.stack(out_y1, dim=1)
        inv_y1 = torch.flip(out_y1[:, 2:4], dims=[-1]).view(b, 2, -1, p*q)
        wh_y1 = torch.transpose(out_y1[:, 1].view(b, -1, q, q), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        invwh_y1 = torch.transpose(inv_y1[:, 1].view(b, -1, q, q), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        y1 = out_y1[:, 0] + inv_y1[:, 0] + wh_y1 + invwh_y1
        y1 = y1.transpose(dim0=1, dim1=2).contiguous()  # (B, 256, 128)

        for i in range(4):
            yi2 = selective_scan_fn(
                xs2.view(b, 4, -1, p*q)[:, i], dts2.view(b, 4, -1, p*q)[:, i],
                As2.view(4, -1, N)[i], Bs2[:, i].unsqueeze(1), Cs2[:, i].unsqueeze(1), Ds2.view(4, -1)[i],
                delta_bias=dt_projs_bias2.view(4, -1)[i],
                delta_softplus=True,
            ).view(b, -1, p*q)
            out_y2.append(yi2)
        out_y2 = torch.stack(out_y2, dim=1)
        inv_y2 = torch.flip(out_y2[:, 2:4], dims=[-1]).view(b, 2, -1, p*q)
        wh_y2 = torch.transpose(out_y2[:, 1].view(b, -1, p, p), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        invwh_y2 = torch.transpose(inv_y2[:, 1].view(b, -1, p, p), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        y2 = out_y2[:, 0] + inv_y2[:, 0] + wh_y2 + invwh_y2
        y2 = y2.transpose(dim0=1, dim1=2).contiguous()  # (B, 256, 128)

        for i in range(4):
            yi3 = selective_scan_fn(
                xs3.view(b, 4, -1, p*q)[:, i], dts3.view(b, 4, -1, p*q)[:, i],
                As3.view(4, -1, N)[i], Bs3[:, i].unsqueeze(1), Cs3[:, i].unsqueeze(1), Ds3.view(4, -1)[i],
                delta_bias=dt_projs_bias3.view(4, -1)[i],
                delta_softplus=True,
            ).view(b, -1, p*q)
            out_y3.append(yi3)
        out_y3 = torch.stack(out_y3, dim=1)
        inv_y3 = torch.flip(out_y3[:, 2:4], dims=[-1]).view(b, 2, -1, p*q)
        wh_y3 = torch.transpose(out_y3[:, 1].view(b, -1, p, p), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        invwh_y3 = torch.transpose(inv_y3[:, 1].view(b, -1, p, p), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        y3 = out_y3[:, 0] + inv_y3[:, 0] + wh_y3 + invwh_y3
        y3 = y3.transpose(dim0=1, dim1=2).contiguous()  # (B, 256, 128)

        for i in range(4):
            yi4 = selective_scan_fn(
                xs4.view(b, 4, -1, p*q)[:, i], dts4.view(b, 4, -1, p*q)[:, i],
                As4.view(4, -1, N)[i], Bs4[:, i].unsqueeze(1), Cs4[:, i].unsqueeze(1), Ds4.view(4, -1)[i],
                delta_bias=dt_projs_bias4.view(4, -1)[i],
                delta_softplus=True,
            ).view(b, -1, p*q)
            out_y4.append(yi4)
        out_y4 = torch.stack(out_y4, dim=1)
        inv_y4 = torch.flip(out_y4[:, 2:4], dims=[-1]).view(b, 2, -1, p*q)
        wh_y4 = torch.transpose(out_y4[:, 1].view(b, -1, p, p), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        invwh_y4 = torch.transpose(inv_y4[:, 1].view(b, -1, p, p), dim0=2, dim1=3).contiguous().view(b, -1, p*q)
        y4 = out_y4[:, 0] + inv_y4[:, 0] + wh_y4 + invwh_y4
        y4 = y4.transpose(dim0=1, dim1=2).contiguous()  # (B, 256, d_model*expand / 4)
        y = torch.cat((y1, y2, y3, y4), dim=-1)

        y = self.out_norm(y).view(b, p, p, -1)
        y = y * z
        out = self.out_proj(y)

        return out

class Multihead_Mamba(nn.Module):
    def __init__(self, dim=256):
        super(Multihead_Mamba, self).__init__()
        self.mamba_ms = MAMBA(dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp_ms = nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Linear(dim*2,dim))

    def forward(self, ms):
        result1_ms = ms + self.mamba_ms(self.norm(ms))
        result_ms = result1_ms + self.mlp_ms(self.norm(result1_ms))
        return result_ms

class Skip(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Skip, self).__init__()
        self.conv = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=1, stride=1, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x1, x2, x3):
        x = torch.cat([x1, x2, x3], dim=1)
        return self.conv(x)

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            # padding = kernel_size // 2 -1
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
    def __init__(self, in_channel, out_channel):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x):
        return self.main(x) + x

class DBlock(nn.Module):
    def __init__(self, channel, num_res=1):
        super(DBlock, self).__init__()

        layers = [ResBlock(channel, channel) for _ in range(num_res)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class FFBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(FFBlock, self).__init__()

        self.conv_1_1 = nn.Sequential(
            BasicConv(in_channels*2, in_channels*2, kernel_size=3, stride=1, relu=True),
            BasicConv(in_channels*2, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=True),
        )
        self.conv_1_2 = nn.Sequential(
            BasicConv(in_channels * 2, in_channels * 2, kernel_size=3, stride=1, relu=True),
            BasicConv(in_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=True),
        )
        self.channel_weights_1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.channel_weights_2 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.conv_2 = nn.Sequential(
            BasicConv(in_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
        )


    def forward(self, en1, en2):
        cat_1_1 = torch.cat([en1, en2], dim=1)  # b,32,320,320+b,32,320,320 -> b,64,320,320
        cat_1_2 = torch.cat([en1, en2], dim=1)  # b,32,320,320+b,32,320,320 -> b,64,320,320
        shallow_conv_1_1 = self.conv_1_1(cat_1_1)  # b,64,320,320 -> b,32,320,320  (3层卷积 64-64 64-32 32-32)
        shallow_conv_1_2 = self.conv_1_2(cat_1_2)  # b,64,320,320 -> b,32,320,320  (3层卷积 64-64 64-32 32-32)

        channel_weights_1 = self.channel_weights_1(shallow_conv_1_1)  # b,32,320,320 -> b,32,320,320  (1层卷积 32-32)
        channel_weights_2 = self.channel_weights_2(shallow_conv_1_2)  # b,32,320,320 -> b,32,320,320  (1层卷积 32-32)
        x_1 = en1 * channel_weights_1
        x_2 = en2 * channel_weights_2
        cat_2 = torch.cat([x_1, x_2], dim=1)
        fus = self.conv_2(cat_2)

        return fus

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownSample, self).__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.down(x)
        return x

class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.up(x)
        return x

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.patch = nn.Sequential(
            BasicConv(1, 32, kernel_size=3, relu=True, stride=1), # b,1,320,320 - b,32,320,320
        )
        self.VSSBlock_1 = Multihead_Mamba(32)
        self.VSSBlock_2 = Multihead_Mamba(64)
        self.VSSBlock_3 = Multihead_Mamba(128)

        self.Down_2 = nn.Sequential(Permute(0,3,1,2), DownSample(32,128), Permute(0,2,3,1))
        self.Down_3 = nn.Sequential(Permute(0,3,1,2), DownSample(64,256), Permute(0,2,3,1))

    def forward(self, input):
        en_outputs = list()
        input = self.patch(input)
        input = input.permute(0, 2, 3, 1)

        f1 = self.VSSBlock_1(input)
        f2 = self.VSSBlock_2(Select_Head(self.Down_2(f1), 160, 128))
        f3 = self.VSSBlock_3(Select_Head(self.Down_3(f2), 80, 256))

        f1 = f1.permute(0, 3, 1, 2)
        f2 = f2.permute(0, 3, 1, 2)
        f3 = f3.permute(0, 3, 1, 2)
        en_outputs.append(f1)
        en_outputs.append(f2)
        en_outputs.append(f3)
        # f2 = self.VSSBlock_2(self.Down_2(f1))
        # f3 = self.VSSBlock_3(self.Down_3(f2))
        return en_outputs

class Decoder(nn.Module):
    def __init__(self, num_res=1, is_seg = False, num_classes=6):
        super(Decoder, self).__init__()
        base_channel = 32
        self.is_seg = is_seg
        self.num_classes = num_classes
        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=3, relu=True, stride=1, transpose=True),
            BasicConv(base_channel * 2, base_channel, kernel_size=3, relu=True, stride=1, transpose=True),
            BasicConv(32, 1, kernel_size=3, relu=False, stride=1)
        ])
        self.up32 = UpSample(base_channel * 2,base_channel * 2)
        self.up21 = UpSample(base_channel,base_channel)

        self.Skips = nn.ModuleList([
            Skip(base_channel * 7, base_channel * 1),
            Skip(base_channel * 7, base_channel * 2)

        ])
        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])
        self.classifier = nn.Sequential(
            nn.Conv2d(32, self.num_classes, kernel_size=1),
        )
    def forward(self, inputs):

        inputs_12 = F.interpolate(inputs[0], scale_factor=0.5)
        inputs_21 = F.interpolate(inputs[1], scale_factor=2)
        inputs_32 = F.interpolate(inputs[2], scale_factor=2)
        inputs_31 = F.interpolate(inputs_32, scale_factor=2)

        skip_2 = self.Skips[1](inputs_12, inputs[1], inputs_32)
        skip_1 = self.Skips[0](inputs[0], inputs_21, inputs_31)

        res1 = self.Decoder[0](inputs[2])
        de_3 = self.feat_extract[0](res1)
        x_32 = self.up32(de_3)

        cat_2 = torch.cat([x_32, skip_2], dim=1)
        x_2 = self.Convs[0](cat_2)
        res2 = self.Decoder[1](x_2)
        de_2 = self.feat_extract[1](res2)
        x_21 = self.up21(de_2)

        cat_1 = torch.cat([x_21, skip_1], dim=1)
        x_1 = self.Convs[1](cat_1)
        res3 = self.Decoder[2](x_1)

        if self.is_seg:
            seg_head = self.classifier(res3)
            return seg_head
        else:
            de_1 = self.feat_extract[2](res3)
            return de_1

class DSCResBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(DSCResBlock, self).__init__()

        self.main = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1, groups=in_channel),
            nn.Conv2d(in_channel, out_channel, kernel_size=1)
        )

    def forward(self, x):
        return self.main(x) + x

class SFBlock(nn.Module):
    def __init__(self):
        super(SFBlock, self).__init__()
        channels = [32, 64, 128]
        self.body_1 = DSCResBlock(channels[0], channels[0])
        self.body_2 = DSCResBlock(channels[1], channels[1])
        self.body_3 = DSCResBlock(channels[2], channels[2])

    def forward(self, inp_feats):
        seg_fea_1 = self.body_1(inp_feats[0])
        seg_fea_2 = self.body_2(inp_feats[1])
        seg_fea_3 = self.body_3(inp_feats[2])
        return [seg_fea_1, seg_fea_2, seg_fea_3]

class SelfAttention(nn.Module):
    def __init__(self, in_channels, h):
        super(SelfAttention, self).__init__()
        assert in_channels % h == 0
        self.in_channels = in_channels
        self.head_channels = in_channels // h
        self.h = h
        self.que_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.key_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.val_proj = nn.Linear(in_channels, self.h * self.head_channels)
        self.out_proj = nn.Linear(self.h * self.head_channels, in_channels)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        B, N = x.shape[:2]
        q = self.que_proj(x).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)  # b n c->b n h c/h->b h n c/h
        k = self.key_proj(x).view(B, N, self.h, self.head_channels).permute(0, 2, 3, 1)  # b c c/h n
        v = self.val_proj(x).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)  # b h n c/h
        att = torch.matmul(q,k) / np.sqrt(self.head_channels)  # b c n n
        att = torch.softmax(att, -1)
        out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(B, N, self.h * self.head_channels)  # b c n c/h -> b n h c/h->b n c
        out = self.out_proj(out)

        return out

class CrossTaskModule(nn.Module):
    def __init__(self, in_channels,high=32, width=32):
        super(CrossTaskModule, self).__init__()
        self.in_channels = in_channels
        self.h = 8
        self.high = high
        self.width = width
        self.avgpool = nn.AdaptiveAvgPool2d((self.high, self.width))
        self.ln_input = nn.LayerNorm(in_channels)
        self.ln_output = nn.LayerNorm(in_channels)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.bn2 = nn.BatchNorm2d(self.in_channels)
        self.sa = SelfAttention(self.in_channels, self.h)
        self.mlp1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )
        self.mlp2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )
    def forward(self, fus, seg):
        B, C, H, W = fus.shape
        fus_fea = self.avgpool(fus)
        seg_fea = self.avgpool(seg)
        fus_fea = self.bn1(fus_fea)
        seg_fea = self.bn2(seg_fea)
        fus_flat = fus_fea.view(B, C, -1)
        seg_flat = seg_fea.view(B, C, -1)

        mt_flat = torch.cat((fus_flat, seg_flat), dim=2)

        mt_flat = mt_flat.permute(0, 2, 1)
        mt_flat = self.sa(mt_flat)
        mt_flat = self.ln_output(mt_flat)

        mt_flat = mt_flat.view(B, 2, self.high, self.width, self.in_channels)
        mt = mt_flat.permute(0, 1, 4, 2, 3)
        fus_out = mt[:, 0, :, :, :].contiguous().view(B, self.in_channels, self.high, self.width)
        seg_out = mt[:, 1, :, :, :].contiguous().view(B, self.in_channels, self.high, self.width)

        fus_res = self.mlp1(fus_out)
        seg_res = self.mlp2(seg_out)

        return fus_res, seg_res

class CrossAttention(nn.Module):

    def __init__(self, in_channels, h):
        super(CrossAttention, self).__init__()
        assert in_channels % h == 0
        self.in_channels = in_channels
        self.head_channels = in_channels // h
        self.h = h

        # key, query, value projections for all heads
        self.que_proj = nn.Linear(in_channels, self.h * self.head_channels)  # query projection
        self.key_proj = nn.Linear(in_channels, self.h * self.head_channels)  # key projection
        self.val_proj = nn.Linear(in_channels, self.h * self.head_channels)  # value projection
        self.out_proj = nn.Linear(self.h * self.head_channels, in_channels)  # output projection

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, ctf, st):
        B, N = st.shape[:2]
        st_q = self.que_proj(ctf).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)  # b n h c/h->b h n c/h
        ctf_k = self.key_proj(ctf).view(B, N, self.h, self.head_channels).permute(0, 2, 1, 3)   # b n h c/h->b h n c/h
        ctf_v = self.val_proj(ctf).view(B, N, self.h, self.head_channels).permute(0, 2, 3, 1)  # b n h c/h->b h c/h n
        # Self-Attention
        att = torch.matmul(ctf_k, ctf_v) / np.sqrt(self.head_channels)

        # get attention matrix
        att = torch.softmax(att, -1)
        # output
        query_res = torch.matmul(att, st_q).permute(0, 2, 1, 3).contiguous().view(B, N, self.h * self.head_channels)  #b h n c/h->b n h c/h-> b n c
        query_res = self.out_proj(query_res)

        return query_res

class CTQModule(nn.Module):
    def __init__(self, in_channels, high=32, width=32):
        super(CTQModule, self).__init__()
        self.in_channels = in_channels
        self.h = 8
        self.high = high
        self.width = width
        self.avgpool = nn.AdaptiveAvgPool2d((self.high, self.width))
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.bn2 = nn.BatchNorm2d(self.in_channels)
        self.ln_input_1 = nn.LayerNorm(self.in_channels)
        self.ln_input_2 = nn.LayerNorm(self.in_channels)
        self.ln_output = nn.LayerNorm(self.in_channels)
        self.cs = CrossAttention(self.in_channels, self.h)
    def forward(self, ctf, st):
        B, C, H, W = st.shape
        ctf_fea = ctf
        # AvgPooling for reduce the dimension due to expensive computation
        st_fea = self.avgpool(st)  # 20 20

        ctf_flat = ctf_fea.view(B, C, -1).permute(0, 2, 1)  # B N C
        st_flat = st_fea.view(B, C, -1).permute(0, 2, 1)  # B N C

        query_out = self.cs(ctf_flat, st_flat)
        query_out = self.ln_output(query_out)
        query_out = query_out.permute(0, 2, 1).contiguous().view(B, C, self.high, self.width)

        query_out = F.interpolate(query_out, size=([H, W]), mode='bilinear')

        query_res = st + query_out

        return query_res

class SALayer(nn.Module):
    def __init__(self, channel, reduction=4, bias=False):
        super(SALayer, self).__init__()
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
                nn.PReLU(),
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
                nn.Sigmoid()
        )

    def forward(self, x):
        y = self.conv_du(x)
        return x*y

class FDBlock(nn.Module):
    """ Feature Decoupled block"""
    def __init__(self, in_channels = [32, 64, 128]):
        super(FDBlock, self).__init__()
        self.sa_0 = SALayer(in_channels[0], reduction=4, bias=False)
        self.sa_1 = SALayer(in_channels[1], reduction=4, bias=False)
        self.sa_2 = SALayer(in_channels[2], reduction=4, bias=False)

    def forward(self, fus_fea, modality_fea):#B C H W -> 6 128 80 80
        m_0 = self.sa_0(modality_fea[0])
        x_0 = fus_fea[0] - m_0

        m_1 = self.sa_1(modality_fea[1])
        x_1 = fus_fea[1] - m_1

        m_2 = self.sa_2(modality_fea[2])
        x_2 = fus_fea[2] - m_2

        return [x_0, x_1, x_2]

class Fusion(nn.Module):
    def __init__(self,):
        super(Fusion, self).__init__()
        self.fusion_1 = FFBlock(in_channels=32, out_channels=32)
        self.fusion_2 = FFBlock(in_channels=64, out_channels=64)
        self.fusion_3 = FFBlock(in_channels=128, out_channels=128)

    def forward(self, ir, rgb):
        fus_fea_1 = self.fusion_1(ir[0], rgb[0])
        fus_fea_2 = self.fusion_2(ir[1], rgb[1])
        fus_fea_3 = self.fusion_3(ir[2], rgb[2])
        fus_feas = [fus_fea_1, fus_fea_2, fus_fea_3]

        return fus_feas

class InteractionExpert(nn.Module):
    def __init__(self):
        super(InteractionExpert, self).__init__()
        self.fusion = Fusion()

    def forward(self, ir, rgb):
        fus1 = self.fusion(ir, rgb)  # 3,b,c,h,w
        fus2 = self.fusion(rgb, rgb)
        fus3 = self.fusion(ir, ir)

        return fus1, fus2, fus3

class Net(nn.Module):
    def __init__(self, num_classes):
        super(Net, self).__init__()
        self.encoder_1 = Encoder()
        self.encoder_2 = Encoder()
        self.decoder = Decoder()
        self.seghead = Decoder(is_seg=True, num_classes=num_classes)
        self.sfb = SFBlock()
        self.ctf_1 = CrossTaskModule(in_channels=32, high=32, width=32)
        self.ctf_2 = CrossTaskModule(in_channels=64, high=16, width=16)
        self.ctf_3 = CrossTaskModule(in_channels=128, high=8, width=8)
        self.ctq_fus_1 = CTQModule(in_channels=32, high=32, width=32)
        self.ctq_seg_1 = CTQModule(in_channels=32, high=32, width=32)
        self.ctq_fus_2 = CTQModule(in_channels=64, high=16, width=16)
        self.ctq_seg_2 = CTQModule(in_channels=64, high=16, width=16)
        self.ctq_fus_3 = CTQModule(in_channels=128, high=8, width=8)
        self.ctq_seg_3 = CTQModule(in_channels=128, high=8, width=8)
        self.fdb_1 = FDBlock()
        self.fdb_2 = FDBlock()

        self.Agent = FusionAgent()
        self.noise_std = 0.01

        self.interaction_experts = nn.ModuleList([InteractionExpert() for _ in range(3)])

    def cosine_similarity(self, x, y):
        b,c,h,w = x.shape
        x_flat = x.view(b, c, h*w)
        y_flat = y.view(b, c, h*w)
        cos_sim = F.cosine_similarity(x_flat, y_flat, dim=1)
        loss = cos_sim.mean()
        return loss # (-1,1)
    def uniqueness_loss_single(self, anchor, pos, neg):
        sim_12_1 = self.cosine_similarity(anchor[0], pos[0])
        sim_12_2 = self.cosine_similarity(anchor[1], pos[1])
        sim_12_3 = self.cosine_similarity(anchor[2], pos[2])
        sim_12 = (sim_12_1 + sim_12_2 + sim_12_3) / 3
        sim_13_1 = self.cosine_similarity(anchor[0], neg[0])
        sim_13_2 = self.cosine_similarity(anchor[1], neg[1])
        sim_13_3 = self.cosine_similarity(anchor[2], neg[2])
        sim_13 = (sim_13_1 + sim_13_2 + sim_13_3) / 3

        return 2 + sim_13 - sim_12  # (0,4)
    def redundancy_loss(self, anchor, pos, pos2):
        sim_12_1 = self.cosine_similarity(anchor[0], pos[0])
        sim_12_2 = self.cosine_similarity(anchor[1], pos[1])
        sim_12_3 = self.cosine_similarity(anchor[2], pos[2])
        sim_12 = (sim_12_1 + sim_12_2 + sim_12_3) / 3
        sim_13_1 = self.cosine_similarity(anchor[0], pos2[0])
        sim_13_2 = self.cosine_similarity(anchor[1], pos2[1])
        sim_13_3 = self.cosine_similarity(anchor[2], pos2[2])
        sim_13 = (sim_13_1 + sim_13_2 + sim_13_3) / 3

        return 2 - sim_12 - sim_13
    def normal_pdf(self, x, mu, sigma):
        # return torch.exp((-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)))
        return torch.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))

    def forward(self, ir, rgb, target_seg, is_test):
        f_ir = self.encoder_1(ir)
        f_rgb = self.encoder_2(rgb)
        res_ir = self.decoder(f_ir)
        res_rgb = self.decoder(f_rgb)
        expert_outputs = []
        for expert in self.interaction_experts:
            expert_output = expert(f_ir, f_rgb)
            expert_outputs.append(expert_output)
        all_logits = torch.cat([output[0][2] for output in expert_outputs], dim=1)
        alpha, beta, gamma = self.Agent(all_logits)
        fus_fea_1 = alpha.view(-1, 1, 1, 1) * expert_outputs[0][0][0] + beta.view(-1, 1, 1, 1) * expert_outputs[1][0][0] + gamma.view(-1, 1, 1, 1) * expert_outputs[2][0][0]
        fus_fea_2 = alpha.view(-1, 1, 1, 1) * expert_outputs[0][0][1] + beta.view(-1, 1, 1, 1) * expert_outputs[1][0][1] + gamma.view(-1, 1, 1, 1) * expert_outputs[2][0][1]
        fus_fea_3 = alpha.view(-1, 1, 1, 1) * expert_outputs[0][0][2] + beta.view(-1, 1, 1, 1) * expert_outputs[1][0][2] + gamma.view(-1, 1, 1, 1) * expert_outputs[2][0][2]
        fus_feas = [fus_fea_1, fus_fea_2, fus_fea_3]
        seg_feas = self.sfb(fus_feas)
        ctf_fus_1, ctf_seg_1 = self.ctf_1(fus_feas[0], seg_feas[0])
        ctf_fus_2, ctf_seg_2 = self.ctf_2(fus_feas[1], seg_feas[1])
        ctf_fus_3, ctf_seg_3 = self.ctf_3(fus_feas[2], seg_feas[2])
        query_fus_1 = self.ctq_fus_1(ctf_fus_1, fus_feas[0])
        query_seg_1 = self.ctq_seg_1(ctf_seg_1, seg_feas[0])
        query_fus_2 = self.ctq_fus_2(ctf_fus_2, fus_feas[1])
        query_seg_2 = self.ctq_seg_2(ctf_seg_2, seg_feas[1])
        query_fus_3 = self.ctq_fus_3(ctf_fus_3, fus_feas[2])
        query_seg_3 = self.ctq_seg_3(ctf_seg_3, seg_feas[2])
        query_fus = [query_fus_1, query_fus_2, query_fus_3]
        query_seg = [query_seg_1, query_seg_2, query_seg_3]
        dec_ir = self.fdb_1(query_fus, f_rgb)
        dec_rgb = self.fdb_2(query_fus, f_ir)
        recon_dec_ir = self.decoder(dec_ir)
        recon_dec_rgb = self.decoder(dec_rgb)
        res_seg = self.seghead(query_seg)
        fus = self.decoder(query_fus)
        if is_test == 1:
            return fus
        CE_criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')
        Dice_criterion = DiceLoss(smooth=0.05, ignore_index=255)
        loss_seg = Dice_criterion(res_seg, target_seg) + CE_criterion(res_seg, target_seg)  # to(torch.int64)
        uniqueness_losses = 0
        anchor_1 = expert_outputs[0][0]  # 3,b,c,h,w
        neg_1 = expert_outputs[0][1]  # i=1 就是y[1]消极 y[2]积极   i=2 就是y[1]积极 y[2]消极
        pos_1 = expert_outputs[0][2]
        uniqueness_loss_1 = self.uniqueness_loss_single(anchor_1, pos_1, neg_1)
        uniqueness_losses += uniqueness_loss_1
        anchor_2 = expert_outputs[1][0]  # 3,b,c,h,w
        neg_2 = expert_outputs[1][2]  # i=1 就是y[1]消极 y[2]积极   i=2 就是y[1]积极 y[2]消极
        pos_2 = expert_outputs[1][1]
        uniqueness_loss_2 = self.uniqueness_loss_single(anchor_2, pos_2, neg_2)
        uniqueness_losses += uniqueness_loss_2
        redundancy_output = expert_outputs[2]
        redundancy_anchor = redundancy_output[0]
        redundancy_positives_1 = redundancy_output[1]
        redundancy_positives_2 = redundancy_output[2]
        redundancy_loss = self.redundancy_loss(redundancy_anchor, redundancy_positives_1, redundancy_positives_2)
        interaction_losses = uniqueness_losses + redundancy_loss
        reward, weighted_reward = self.Agent.cal_reward(loss_seg, redundancy_loss, uniqueness_loss_1, uniqueness_loss_2)
        self.Agent.update(alpha, beta, gamma, loss_seg, reward, redundancy_loss, uniqueness_loss_1, uniqueness_loss_2)
        alpha_sampled = alpha + torch.randn_like(alpha) * self.noise_std
        beta_sampled = beta + torch.randn_like(beta) * self.noise_std
        gamma_sampled = gamma + torch.randn_like(gamma) * self.noise_std
        RL = (1/reward) * (
                torch.log(self.normal_pdf(alpha_sampled, alpha, self.noise_std)) +
                torch.log(self.normal_pdf(beta_sampled, beta, self.noise_std)) +
                torch.log(self.normal_pdf(gamma_sampled, gamma, self.noise_std)))
        RL = RL * 0.01
        return res_ir, res_rgb, recon_dec_ir, recon_dec_rgb, res_seg, fus, interaction_losses, loss_seg, RL


import torch
from torch import nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_,DropPath
import math
from mamba_ssm import Mamba
import sys
from pytorch_wavelets import DWTForward

class WCA(nn.Module):
    """Wavelet Channel Attention.

    A one-level Haar DWT separates low- and high-frequency responses. Global
    descriptors from the low-frequency band and the fused high-frequency
    bands are concatenated and mapped to channel weights by an MLP.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels

        # a. 2D DWT 模块
        self.dwt = DWTForward(J=1, mode='zero', wave='haar')

        # b. 全局平均池化
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # c. [新] MLP (输入通道为 2 * channels)
        input_channels_mlp = channels * 2 
        mid_channels = max(8, input_channels_mlp // reduction)
        
        self.mlp = nn.Sequential(
            # 1. 降维: [B, 2*C, 1, 1] -> [B, mid_C, 1, 1]
            nn.Conv2d(input_channels_mlp, mid_channels, 1, 1, 0, bias=False),
            nn.GroupNorm(max(1, mid_channels // 4), mid_channels),
            nn.ReLU(inplace=True),
            # 2. 升维: [B, mid_C, 1, 1] -> [B, C, 1, 1] (输出必须是 C !)
            nn.Conv2d(mid_channels, channels, 1, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        
        # 1. 应用 2D DWT
        Yl, Yh_list = self.dwt(x) 
        Yh = Yh_list[0] # Yh shape: [B, C, 3, H/2, W/2]

        # 2. 分别对 4 个子带进行 GAP
        
        # 低频: [B, C, 1, 1]
        yl_gap = self.gap(Yl)
        
        # 高频 [LH, HL, HH]: [B, C, 3, 1, 1]
        yh_gaps = F.adaptive_avg_pool2d(Yh, (1, 1)) # [B, C, 3, 1, 1]
        
        # 3. [新] 融合高频 (使用加法)
        yh_fused_gap = torch.sum(yh_gaps, dim=2) # [B, C, 1, 1]
        
        # 4. [新] 拼接 (Concat) 低频和高频
        # (B, 2*C, 1, 1)
        channel_vec = torch.cat([yl_gap, yh_fused_gap], dim=1)
        
        # 5. 通过新的 MLP 得到通道权重
        # [B, 2*C, 1, 1] -> [B, C, 1, 1]
        weights = self.mlp(channel_vec)

        return weights

class WFAM(nn.Module):
    """
    Wavelet Frequency Attention Module (WFAM).
    WCA replaces the standard squeeze-and-excitation operation.
    """
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, 
                 expansion_factor=6, use_wca=True): # 'use_se' -> 'use_wca'
        super().__init__()
        
        self.use_residual = (in_c == out_c) and (stride == 1)
        expanded_c = in_c * expansion_factor
        padding = (kernel_size - 1) // 2
        
        layers = []
        
        # 1. 升维 (Expansion)
        if expansion_factor != 1:
            layers.append(nn.Conv2d(in_c, expanded_c, 1, bias=False))
            layers.append(nn.GroupNorm(4, expanded_c)) 
            layers.append(nn.GELU())
        
        # 2. 深度可分离卷积 (Depthwise Conv)
        layers.append(nn.Conv2d(expanded_c, expanded_c, kernel_size, stride, 
                                padding, groups=expanded_c, bias=False))
        layers.append(nn.GroupNorm(4, expanded_c))
        layers.append(nn.GELU())
        
        # 3. Wavelet Channel Attention (WCA)
        if use_wca:
            # (在 nn.Sequential 内部应用注意力)
            class ApplyWCA(nn.Module):
                def __init__(self, channels):
                    super().__init__()
                    self.wca = WCA(channels)
                def forward(self, x):
                    weights = self.wca(x)
                    return x * weights
            
            layers.append(ApplyWCA(channels=expanded_c))
            
        # 4. 降维 (Projection)
        layers.append(nn.Conv2d(expanded_c, out_c, 1, bias=False))
        layers.append(nn.GroupNorm(4, out_c))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.block(x)
        else:
            return self.block(x)
        

# -------------------------------------------------------------------------
# 3. 依赖: LayerNorm2d (来自您的代码)
# -------------------------------------------------------------------------
class LayerNorm2d(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError("data_format 必须是 'channels_last' 或 'channels_first'")
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)
            return x
        elif self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


class GSS(nn.Module):
    """Global Selective Scan with four directional Mamba sequences."""

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if dim % 4 != 0:
            raise ValueError("GSS channel dimension must be divisible by four")

        self.norm = LayerNorm2d(dim)
        self.chunk_dim = dim // 4
        self.v_fwd = Mamba(
            d_model=self.chunk_dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.v_bwd = Mamba(
            d_model=self.chunk_dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.h_fwd = Mamba(
            d_model=self.chunk_dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.h_bwd = Mamba(
            d_model=self.chunk_dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        batch, _, height, width = x.shape
        x = self.norm(x)
        v_fwd, v_bwd, h_fwd, h_bwd = [
            part.contiguous() for part in torch.chunk(x, 4, dim=1)
        ]

        v_fwd_scan = v_fwd.permute(0, 3, 1, 2).contiguous().reshape(
            batch * width, height, self.chunk_dim
        )
        v_bwd_scan = v_bwd.permute(0, 3, 1, 2).contiguous().reshape(
            batch * width, height, self.chunk_dim
        )
        v_fwd_out = self.v_fwd(v_fwd_scan)
        v_bwd_out = self.v_bwd(torch.flip(v_bwd_scan, dims=[1]).contiguous())
        v_bwd_out = torch.flip(v_bwd_out, dims=[1])
        v_fwd_out = v_fwd_out.reshape(
            batch, width, self.chunk_dim, height
        ).permute(0, 2, 3, 1)
        v_bwd_out = v_bwd_out.reshape(
            batch, width, self.chunk_dim, height
        ).permute(0, 2, 3, 1)

        h_fwd_scan = h_fwd.permute(0, 2, 1, 3).contiguous().reshape(
            batch * height, width, self.chunk_dim
        )
        h_bwd_scan = h_bwd.permute(0, 2, 1, 3).contiguous().reshape(
            batch * height, width, self.chunk_dim
        )
        h_fwd_out = self.h_fwd(h_fwd_scan)
        h_bwd_out = self.h_bwd(torch.flip(h_bwd_scan, dims=[1]).contiguous())
        h_bwd_out = torch.flip(h_bwd_out, dims=[1])
        h_fwd_out = h_fwd_out.reshape(
            batch, height, self.chunk_dim, width
        ).permute(0, 2, 1, 3)
        h_bwd_out = h_bwd_out.reshape(
            batch, height, self.chunk_dim, width
        ).permute(0, 2, 1, 3)

        scanned = torch.cat(
            [v_fwd_out, v_bwd_out, h_fwd_out, h_bwd_out], dim=1
        )
        return self.proj(scanned)

class GLGM(nn.Module):
    """Gated Local-Global Hybrid Module.

    Half of the channels follow a local WFAM branch and half follow a global
    GSS branch. Their concatenated features are modulated by a learned gate,
    projected with a pointwise convolution, and added to the residual path.
    """
    def __init__(self, 
                 dim, 
                 d_state=16, 
                 d_conv=4, 
                 expand=2,
                 drop_prob=0.2,
                 **kwargs):
        super().__init__()
        self.dim = dim
        
        self.dim_cnn = dim // 2
        self.dim_mamba = dim // 2

        # ----------------- Local branch: WFAM -----------------
        self.cnn_branch = WFAM(
            in_c=self.dim_cnn,
            out_c=self.dim_cnn,
            expansion_factor=4
        )

        # ----------------- 分支 2: Global Selective Scan -----------------
        self.gss = GSS(
            dim=self.dim_mamba,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        # ----------------- Gated fusion -----------------
        self.gate_conv = nn.Conv2d(dim, dim, kernel_size=1) 
        
        # Pointwise projection keeps the original channel dimension.
        self.merge_conv = nn.Conv2d(dim, dim, kernel_size=1) 
        
        # ----------------- Residual connection -----------------
        self.skip_scale = nn.Parameter(torch.ones(1))
        self.drop_path = DropPath(drop_prob) if drop_prob > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x 
        
        x_cnn, x_mamba = torch.chunk(x, 2, dim=1)

        # --- Local WFAM branch ---
        out_cnn = self.cnn_branch(x_cnn)

        # --- 分支 2: GSS ---
        out_mamba = self.gss(x_mamba)
        
        # ----------------- Gated local-global fusion -----------------
        merged = torch.cat([out_cnn, out_mamba], dim=1) # [B, C, H, W]
        gate = torch.sigmoid(self.gate_conv(merged))    # [B, C, H, W]
        out_gated = merged * gate                       # [B, C, H, W]
        
        # Final projection and residual connection.
        out_mix = self.merge_conv(out_gated)
        x_out = shortcut + self.skip_scale * self.drop_path(out_mix)
        
        return x_out
    


class CAB(nn.Module):
    def __init__(self, c_list, split_att='fc'):
        super().__init__()
        c_list_sum = sum(c_list) - c_list[-1]
        self.split_att = split_att
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.get_all_att = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.att1 = nn.Linear(c_list_sum, c_list[0]) if split_att == 'fc' else nn.Conv1d(c_list_sum, c_list[0], 1)
        self.att2 = nn.Linear(c_list_sum, c_list[1]) if split_att == 'fc' else nn.Conv1d(c_list_sum, c_list[1], 1)
        self.att3 = nn.Linear(c_list_sum, c_list[2]) if split_att == 'fc' else nn.Conv1d(c_list_sum, c_list[2], 1)
        self.att4 = nn.Linear(c_list_sum, c_list[3]) if split_att == 'fc' else nn.Conv1d(c_list_sum, c_list[3], 1)
        self.att5 = nn.Linear(c_list_sum, c_list[4]) if split_att == 'fc' else nn.Conv1d(c_list_sum, c_list[4], 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, t1, t2, t3, t4, t5):
        att = torch.cat((self.avgpool(t1), 
                         self.avgpool(t2), 
                         self.avgpool(t3), 
                         self.avgpool(t4), 
                         self.avgpool(t5)), dim=1)
        att = self.get_all_att(att.squeeze(-1).transpose(-1, -2))
        if self.split_att != 'fc':
            att = att.transpose(-1, -2)
        att1 = self.sigmoid(self.att1(att))
        att2 = self.sigmoid(self.att2(att))
        att3 = self.sigmoid(self.att3(att))
        att4 = self.sigmoid(self.att4(att))
        att5 = self.sigmoid(self.att5(att))
        if self.split_att == 'fc':
            att1 = att1.transpose(-1, -2).unsqueeze(-1).expand_as(t1)
            att2 = att2.transpose(-1, -2).unsqueeze(-1).expand_as(t2)
            att3 = att3.transpose(-1, -2).unsqueeze(-1).expand_as(t3)
            att4 = att4.transpose(-1, -2).unsqueeze(-1).expand_as(t4)
            att5 = att5.transpose(-1, -2).unsqueeze(-1).expand_as(t5)
        else:
            att1 = att1.unsqueeze(-1).expand_as(t1)
            att2 = att2.unsqueeze(-1).expand_as(t2)
            att3 = att3.unsqueeze(-1).expand_as(t3)
            att4 = att4.unsqueeze(-1).expand_as(t4)
            att5 = att5.unsqueeze(-1).expand_as(t5)
            
        return att1, att2, att3, att4, att5
    
    
class SAB(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_conv2d = nn.Sequential(nn.Conv2d(2, 1, 7, stride=1, padding=9, dilation=3),
                                          nn.Sigmoid())
    
    def forward(self, t1, t2, t3, t4, t5):
        t_list = [t1, t2, t3, t4, t5]
        att_list = []
        for t in t_list:
            avg_out = torch.mean(t, dim=1, keepdim=True)
            max_out, _ = torch.max(t, dim=1, keepdim=True)
            att = torch.cat([avg_out, max_out], dim=1)
            att = self.shared_conv2d(att)
            att_list.append(att)
        return att_list[0], att_list[1], att_list[2], att_list[3], att_list[4]

    
class SCAB(nn.Module):
    def __init__(self, c_list, split_att='fc'):
        super().__init__()
        
        self.catt = CAB(c_list, split_att=split_att)
        self.satt = SAB()
        
    def forward(self, t1, t2, t3, t4, t5):
        r1, r2, r3, r4, r5 = t1, t2, t3, t4, t5

        satt1, satt2, satt3, satt4, satt5 = self.satt(t1, t2, t3, t4, t5)
        t1, t2, t3, t4, t5 = satt1 * t1, satt2 * t2, satt3 * t3, satt4 * t4, satt5 * t5

        r1_, r2_, r3_, r4_, r5_ = t1, t2, t3, t4, t5
        t1, t2, t3, t4, t5 = t1 + r1, t2 + r2, t3 + r3, t4 + r4, t5 + r5

        catt1, catt2, catt3, catt4, catt5 = self.catt(t1, t2, t3, t4, t5)
        t1, t2, t3, t4, t5 = catt1 * t1, catt2 * t2, catt3 * t3, catt4 * t4, catt5 * t5

        return t1 + r1_, t2 + r2_, t3 + r3_, t4 + r4_, t5 + r5_
    


class WGVM_UNet(nn.Module):
    
    def __init__(self, num_classes=1, input_channels=3, c_list=[8,16,24,32,48,64],
                 split_att='fc', bridge=True,
                 ssm_d_state=16, d_conv=4, expand=2):
        super().__init__()

        self.bridge = bridge
        
        self.encoder1 = WFAM(input_channels, c_list[0], expansion_factor=4) # stride=1
        self.encoder2 = WFAM(c_list[0], c_list[1], expansion_factor=4) # stride=1
        self.encoder3 = WFAM(c_list[1], c_list[2], expansion_factor=4) # stride=1
        self.encoder4 = nn.Sequential(
            nn.Conv2d(c_list[2], c_list[3], kernel_size=1, stride=1),
            GLGM(dim=c_list[3], d_state=ssm_d_state, d_conv=d_conv, expand=expand)
        )
        self.encoder5 = nn.Sequential(
            nn.Conv2d(c_list[3], c_list[4], kernel_size=1, stride=1),
            GLGM(dim=c_list[4], d_state=ssm_d_state, d_conv=d_conv, expand=expand)
        )
        self.encoder6 = nn.Sequential(
            nn.Conv2d(c_list[4], c_list[5], kernel_size=1, stride=1),
            GLGM(dim=c_list[5], d_state=ssm_d_state, d_conv=d_conv, expand=expand)
        )

        if bridge: 
            self.scab = SCAB(c_list, split_att)
            print('SCAB was used')
            
        self.decoder1 = nn.Sequential(
            GLGM(dim=c_list[5], d_state=ssm_d_state, d_conv=d_conv, expand=expand),
            nn.Conv2d(c_list[5], c_list[4], kernel_size=1, stride=1)
        )
        self.decoder2 = nn.Sequential(
            GLGM(dim=c_list[4], d_state=ssm_d_state, d_conv=d_conv, expand=expand),
            nn.Conv2d(c_list[4], c_list[3], kernel_size=1, stride=1)
        )
        self.decoder3 = nn.Sequential(
            GLGM(dim=c_list[3], d_state=ssm_d_state, d_conv=d_conv, expand=expand),
            nn.Conv2d(c_list[3], c_list[2], kernel_size=1, stride=1)
        ) 
        self.decoder4 = WFAM(c_list[2], c_list[1], expansion_factor=4) # stride=1
        self.decoder5 = WFAM(c_list[1], c_list[0], expansion_factor=4) # stride=1
        
        self.ebn4 = nn.GroupNorm(4, c_list[3])
        self.ebn5 = nn.GroupNorm(4, c_list[4])
        self.dbn1 = nn.GroupNorm(4, c_list[4])
        self.dbn2 = nn.GroupNorm(4, c_list[3])
        self.dbn3 = nn.GroupNorm(4, c_list[2])

        # --- [深度监督头] ---
        # 1. 最终输出头 (来自 out1, c_list[0], H/2)
        self.head_0 = nn.Conv2d(c_list[0], num_classes, kernel_size=1) 
        
        # 2. 中间头 1 (来自 out2, c_list[1], H/4)
        self.head_1 = nn.Conv2d(c_list[1], num_classes, kernel_size=1)
        
        # 3. 中间头 2 (来自 out3, c_list[2], H/8)
        self.head_2 = nn.Conv2d(c_list[2], num_classes, kernel_size=1)
        
        # 4. 中间头 3 (来自 out4, c_list[3], H/16) (!!! 新增)
        self.head_3 = nn.Conv2d(c_list[3], num_classes, kernel_size=1)
        
        # 5. 中间头 4 (来自 out5, c_list[4], H/32) (!!! 新增)
        self.head_4 = nn.Conv2d(c_list[4], num_classes, kernel_size=1)
        # --- [修改结束] ---

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
                n = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        
        # --- Encoder ---
        out = self.encoder1(x); out = F.max_pool2d(out, 2, 2); t1 = out # b, c0, H/2
        out = self.encoder2(out); out = F.max_pool2d(out, 2, 2); t2 = out # b, c1, H/4
        out = self.encoder3(out); out = F.max_pool2d(out, 2, 2); t3 = out # b, c2, H/8
        
        out = F.gelu(F.max_pool2d(self.ebn4(self.encoder4(out)),2,2)); t4 = out # b, c3, H/16
        out = F.gelu(F.max_pool2d(self.ebn5(self.encoder5(out)),2,2)); t5 = out # b, c4, H/32

        if self.bridge: t1, t2, t3, t4, t5 = self.scab(t1, t2, t3, t4, t5)
        
        out = F.gelu(self.encoder6(out)) # b, c5, H/32
        
        # --- Decoder ---
        out5 = F.gelu(self.dbn1(self.decoder1(out))); out5 = torch.add(out5, t5) # b, c4, H/32
        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)),scale_factor=(2,2),mode ='bilinear',align_corners=True)); out4 = torch.add(out4, t4) # b, c3, H/16
        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)),scale_factor=(2,2),mode ='bilinear',align_corners=True)); out3 = torch.add(out3, t3) # b, c2, H/8
        
        out2_in = F.interpolate(self.decoder4(out3), scale_factor=(2,2), mode='bilinear', align_corners=True)
        out2 = torch.add(out2_in, t2) # b, c1, H/4
        
        out1_in = F.interpolate(self.decoder5(out2), scale_factor=(2,2), mode='bilinear', align_corners=True)
        out1 = torch.add(out1_in, t1) # b, c0, H/2
        
        # --- [新] 深度监督输出 ---
        
        # 1. 最终输出 (H, W)
        logits_0 = self.head_0(out1)
        out_0 = F.interpolate(logits_0, scale_factor=(2,2), mode='bilinear', align_corners=True)

        if self.training:
            # 2. 中间输出 1 (H/4 -> H)
            logits_1 = self.head_1(out2)
            out_1 = F.interpolate(logits_1, scale_factor=(4,4), mode='bilinear', align_corners=True)
            
            # 3. 中间输出 2 (H/8 -> H)
            logits_2 = self.head_2(out3)
            out_2 = F.interpolate(logits_2, scale_factor=(8,8), mode='bilinear', align_corners=True)

            # 4. 中间输出 3 (H/16 -> H) (!!! 新增)
            logits_3 = self.head_3(out4)
            out_3 = F.interpolate(logits_3, scale_factor=(16,16), mode='bilinear', align_corners=True)

            # 5. 中间输出 4 (H/32 -> H) (!!! 新增)
            logits_4 = self.head_4(out5)
            out_4 = F.interpolate(logits_4, scale_factor=(32,32), mode='bilinear', align_corners=True)

            # (返回所有输出的 Sigmoid 结果) (!!! 修改)
            return (torch.sigmoid(out_0), torch.sigmoid(out_1), torch.sigmoid(out_2),
                    torch.sigmoid(out_3), torch.sigmoid(out_4))
        else:
            # (在评估/测试时, 只返回最终结果)
            return torch.sigmoid(out_0)
        # --- [修改结束] ---



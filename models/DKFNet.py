# -*- coding: utf-8 -*-
"""
Created on Fri May 30 15:02:05 2025

@author: ZCY
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Sep 15 21:41:30 2022

@author: zxc
"""
import torch
from torch import nn
import torch.nn.functional as F
import math
import torch.optim as optim
from einops import rearrange
# from KAN import KANLinear

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_list):
        super().__init__()
        layers = []
        lastv = in_dim
        for hidden in hidden_list:
            layers.append(nn.Linear(lastv, hidden))
            layers.append(nn.ReLU())
            lastv = hidden
        layers.append(nn.Linear(lastv, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        x = self.layers(x)
        return x
    
def flow_warp(x, flow, interp_mode='bilinear', padding_mode='zeros', align_corners=True):
    """Warp an image or feature map with optical flow.

    Args:
        x (Tensor): Tensor with size (n, c, h, w).
        flow (Tensor): Tensor with size (n, h, w, 2), normal value.
        interp_mode (str): 'nearest' or 'bilinear'. Default: 'bilinear'.
        padding_mode (str): 'zeros' or 'border' or 'reflection'.
            Default: 'zeros'.
        align_corners (bool): Before pytorch 1.3, the default value is
            align_corners=True. After pytorch 1.3, the default value is
            align_corners=False. Here, we use the True as default.

    Returns:
        Tensor: Warped image or feature map.
    """
    assert x.size()[-2:] == flow.size()[1:3]
    
    _, _, h, w = x.size()
    # create mesh grid
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h).type_as(x), torch.arange(0, w).type_as(x))
    grid = torch.stack((grid_x, grid_y), 2).float()  # W(x), H(y), 2
    grid.requires_grad = False
    # print('grid:',grid.shape)
    
    vgrid = grid + flow
    # scale grid to [-1,1]
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    vgrid_scaled = torch.stack((vgrid_x, vgrid_y), dim=3)
    output = F.grid_sample(x, vgrid_scaled, mode=interp_mode, padding_mode=padding_mode, align_corners=align_corners)

    # TODO, what if align_corners=False
    return output
def make_coord(shape, ranges=None, flatten=True):
    """ Make coordinates at grid centers.
    """
    coord_seqs = []
    for i, n in enumerate(shape):
        if ranges is None:
            v0, v1 = -1, 1
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret


class SimpleOpticalFlowNet(nn.Module):
    def __init__(self):
        super(SimpleOpticalFlowNet, self).__init__()
        # 定义两个输入帧的卷积层
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 2, kernel_size=3, padding=1)  # 输出两个通道的光流

    def forward(self, x1, x2):
        # 将两个输入帧堆叠在一起
        x = torch.cat((x1, x2), dim=1)
        
        # 通过卷积层
        x = F.leaky_relu(self.conv1(x), 0.1)
        x = F.leaky_relu(self.conv2(x), 0.1)
        flow = F.leaky_relu(self.conv3(x), 0.1)
        
        return flow
class KalmanFilter(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        self.uncertainty_estimator = MLP(emb_dim, emb_dim, hidden_list=[256,128])
        self.kalman_gain_calculator = nn.Sequential(
           nn.Conv2d(emb_dim, emb_dim, kernel_size=3, stride=1, padding=1),
           nn.ReLU(),
           nn.Conv2d(emb_dim, 1, kernel_size=3, stride=1, padding=1),
           nn.ReLU(),
            )
    def predict(self, z_hat, flow):
        # Predict the next state based on the current state and flow (if available)
        flow = rearrange(flow, "n c h w -> n h w c")
        # print('里面：flow:',flow.shape)
        z_prime = flow_warp(z_hat, flow)
        return z_prime

    def update(self, z_code, z_prime, gain):
        # Update the state and uncertainty based on the measurement and Kalman gain
        z_hat = (1 - gain) * z_code + gain * z_prime
        return z_hat

    # def calc_gain(self, z_codes,y_codes):
    #     # print('z_codes:',z_codes.shape)
        
    #     video_length = z_codes.shape[1]
        
    #     height, width = y_codes.shape[3:5]
        
    #     # Assume input shape of uncertainty_estimator to be [(b f) d c]
    #     z_tmp = rearrange(z_codes, "b f c h w -> (b f) (h w) c")
    #     h_codes = z_tmp
    #     # print('h_codes:',h_codes.shape)
    #     h_codes = self.uncertainty_estimator(h_codes)
    #     print('h_codes:',h_codes.shape)
            
    #     h_codes = rearrange(
    #         h_codes, "(b f) (h w) c -> (b f) c h w", h=height, f=video_length)
    #     w_codes = self.kalman_gain_calculator(h_codes)
    #     # print('w_codes:',w_codes.shape)  
    #     w_codes = rearrange(
    #         w_codes, "(b f) c h w -> b f c h w", f=video_length)

    #     # pdb.set_trace()
    #     return w_codes


class DKFNet(nn.Module):
    def __init__(self,HSI_bands=31,MSI_bands=3,hidden_dim=64,scale=4,mlp_dim=[256, 128]):
        super(DKFNet, self).__init__()
        self.hsi_kan = nn.Sequential(
                  nn.Conv2d(HSI_bands, hidden_dim, kernel_size=3, stride=1, padding=1),
                  nn.ReLU(),
                )
        self.msi_kan = nn.Sequential(
                  nn.Conv2d(MSI_bands, hidden_dim, kernel_size=3, stride=1, padding=1),
                  nn.ReLU(),
                )
        self.imnet_spa = MLP(hidden_dim*2+2, out_dim=HSI_bands+1, hidden_list=mlp_dim)
        
        
        self.HSI_bands = HSI_bands
        self.MSI_bands = MSI_bands
        self.hidden_dim = hidden_dim
        self.scale = scale
        self.HSI_bands = HSI_bands
        
        self.kalman_filter = KalmanFilter(emb_dim=hidden_dim)
        # self.spec_adj = KANLinear(hidden_dim,HSI_bands)
        self.flownet = SimpleOpticalFlowNet()
        
        # self.DD = nn.Sequential(
        #    nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1),
        #    nn.PReLU(),
        #    )
        
        
        self.uncertainty = MLP(hidden_dim*2, hidden_dim, hidden_list=mlp_dim)
        self.kalman_gain_calculator = nn.Sequential(
           nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
           nn.ReLU(),
           nn.Conv2d(hidden_dim, HSI_bands-1, kernel_size=3, stride=1, padding=1),
           nn.ReLU(),
            )
        
        
    def get_flow(self, x):
        b, t, c, h, w = x.size()

        x_1 = x[:, :-1, :, :, :].reshape(-1, c, h, w)
        x_2 = x[:, 1:, :, :, :].reshape(-1, c, h, w)
        # print('x_1:',x_1.shape)
        # Forward flow
        
        flows = self.flownet(x_2, x_1).view(b, t - 1, 2, h, w)

        return flows
   
    def query_spa(self, feat, coord, hr_guide):
        # feat: [B, C, h, w]
        # coord: [B, N, 2], N <= H * W
        b, c, h, w = feat.shape  # lr  7x128x8x8
        _, _, H, W = hr_guide.shape  # hr  7x128x64x64
        coord = coord.expand(b, H * W, 2)
        B, N, _ = coord.shape
        # LR centers' coords
        feat_coord = make_coord((h, w), flatten=False).to(feat.device).permute(2, 0, 1).unsqueeze(0).expand(b, 2, h, w)
        q_guide_hr = F.grid_sample(hr_guide, coord.flip(-1).unsqueeze(1), mode='nearest', align_corners=False)[:, :, 0,
                     :].permute(0, 2, 1)  # [B, N, C]
        rx = 1 / h
        ry = 1 / w
        preds = []
        
        for vx in [-1, 1]:
            for vy in [-1, 1]:
                coord_ = coord.clone()

                coord_[:, :, 0] += (vx) * rx
                coord_[:, :, 1] += (vy) * ry

                # feat: [B, c, h, w], coord_: [B, N, 2] --> [B, 1, N, 2], out: [B, c, 1, N] --> [B, c, N] --> [B, N, c]
                q_feat = F.grid_sample(feat, coord_.flip(-1).unsqueeze(1), mode='nearest', align_corners=False)[:, :, 0,
                         :].permute(0, 2, 1)  # [B, N, c]
                q_coord = F.grid_sample(feat_coord, coord_.flip(-1).unsqueeze(1), mode='nearest', align_corners=False)[
                          :, :, 0, :].permute(0, 2, 1)  # [B, N, 2]

                rel_coord = coord - q_coord
                rel_coord[:, :, 0] *= h
                rel_coord[:, :, 1] *= w

                inp = torch.cat([q_feat, q_guide_hr, rel_coord], dim=-1)
                
                pred = self.imnet_spa(inp.view(B * N, -1)).view(B, N, -1)  # [B, N, 2]    #每次的结果都是一个方向预测的
                # print('pred:',pred.shape) #pred: torch.Size([1, 16384, 32])
                preds.append(pred)
                # print('preds:',len(preds))  # preds: 4   四个方向
        preds = torch.stack(preds, dim=-1)  # [B, N, 2, kk]
        # print('preds:',preds.shape)      
        weight = F.softmax(preds[:, :, -1, :], dim=-1)
        # print('weight:',weight.shape)
        ret = (preds[:, :, 0:-1, :] * weight.unsqueeze(-2)).sum(-1, keepdim=True).squeeze(-1)
        ret = ret.permute(0, 2, 1).view(b, -1, H, W)
        return ret
    
    def Kalman_gain(self, x, y):
        
        x = F.interpolate(x, scale_factor=self.scale, mode='bilinear')
        x = torch.cat((x,y),dim = 1)
        # print('xxxx:',x.shape)
        _, t, H, W = y.shape
        x = rearrange(x, "b c h w -> b (h w) c")    
        
        x = self.uncertainty(x)
        # print('xxxx:',x.shape)     #  torch.Size([1, 16384, 64])
        
        x = rearrange(x, "b (h w) c -> b c h w", h=H)    
        # print('xxxx:',x.shape) 
        x = self.kalman_gain_calculator(x)
        # print('yyyy:',x.shape)  
        x = rearrange(x, "b (c f) h w -> b f c h w", c=1)  
          
        return x
    def forward(self, HSI, MSI):
        
        ##################  浅层编码  ##################
        lrhsi_feats = self.hsi_kan(HSI)   # 1,64,8,8
        hrmsi_feats = self.msi_kan(MSI)   # 1,64,128,128
        _, _, H, W = MSI.shape
        coord = make_coord([H, W]).cuda() 
        x_obs = self.query_spa(lrhsi_feats, coord, hrmsi_feats)
        
        # print('aaaaaaaaaaa：',x_obs.shape)
        ################## 计算光流  ##################  
        HSI = F.interpolate(HSI, scale_factor=self.scale, mode='bilinear')
        
        HSI = rearrange(HSI, "b (f c) h w -> b f c h w", f=self.HSI_bands)    
        b, t, c, h, w = HSI.size()                
        flows = self.get_flow(HSI)  
        
        # print('flows:',flows.shape) # torch.Size([1, 30, 2, 128, 128])    30是波段区间段个数   2 表示x和y两个方向
        
        ################## 计算Kalman增益  ##################  
                
        gains = self.Kalman_gain(lrhsi_feats, hrmsi_feats)  
        # print('gains:',gains.shape)
        #正确输入 z_codes: torch.Size([1, 31, 64, 128, 128])
        #正确输出 gains: torch.Size([1, 31, 1, 128, 128])
        
        
       
        
        
        outs = []
        for i in range(self.HSI_bands):
            # print(i)
            if i == 0:
                # print('lrhsi_feats:',lrhsi_feats[:,0,:,:].unsqueeze(1).shape)
                # print('hrmsi_feats:',hrmsi_feats[:,0,:,:].unsqueeze(1).shape)
                x = x_obs[:,0,:,:].unsqueeze(1)
            else:
                # print('lrhsi_feats[:,i,:,:].unsqueeze(1):',lrhsi_feats[:,i,:,:].unsqueeze(1).shape)
                
                # print('prev_out:',prev_out.shape)
                
                x_prime = self.kalman_filter.predict(prev_out.detach(), flows[:, i-1, ...])               
                # print('a[:, i, ...]:',x_obs.shape)
                # print('x_prime:',x_prime.shape)
                # print(' gains[:, i, ...]:', gains.shape)
                x = self.kalman_filter.update(x_obs[:, i, ...], x_prime, gains[:, i-1, ...])
            prev_out = x
            # print('prev_out:',prev_out.shape)
            outs.append(prev_out)
            out = torch.cat(outs, dim=1)
            # print('out:',out.shape)
        return out,0,0,0,0,0

if __name__ == '__main__':
    from thop import profile
    model = DKFNet(HSI_bands=144,MSI_bands=4,hidden_dim=128,scale=3).cuda()
    x = torch.rand(1,144,40,40).cuda()
    y = torch.rand(1,4,120,120).cuda()
    T = model(x,y)
    flops, params = profile(model, inputs=(x.cuda(),y.cuda()))
    flops = flops/1000000000
    print ('flops:',flops)
    print('params_bm:',sum([param.nelement() for param in model.parameters()])/ 1e6)
    print ('params:',params/1000000)
    print(T[0].shape)
    
    
    
    
    
    
    
    
    
    

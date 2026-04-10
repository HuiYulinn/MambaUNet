
import torch.nn as nn
import torch.nn.functional as F
import torch
import datetime
import os	
import time
import timeit
import copy
import numpy as np

from torch.nn import ModuleList
from torch.nn import Conv2d
from torch.nn import LeakyReLU
from net.block import *
from net.block import _equalized_conv2d
from net.WMamba import CCOSS
from FusionMamba import VSSBlock,PatchMerging2D,PatchExpand2D
from ECA import ECAAttention
from MSAAnet import MSAA





##权重初始化
def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)






class Generator(nn.Module):
	"""
	MSG-Unet-GAN的生成器部分
	"""
	def __init__(self,
		img_dim=256,
		patch_dim=16,
		embedding_dim=512,
		num_channels=3,
		num_heads=8,
		num_layers=4,
		hidden_dim=256,
		dropout_rate=0.0,
		attn_dropout_rate=0.0,
		in_ch=3,
		out_ch=3,
		conv_patch_representation=True,
		positional_encoding_type="learned",
		use_eql=True):
		super(Generator, self).__init__()
		assert embedding_dim % num_heads == 0
		assert img_dim % patch_dim == 0

		self.out_ch=out_ch
		self.in_ch=in_ch
		self.img_dim = img_dim
		self.embedding_dim = embedding_dim
		self.num_heads = num_heads
		self.patch_dim = patch_dim
		self.num_channels = num_channels
		self.dropout_rate = dropout_rate
		self.attn_dropout_rate = attn_dropout_rate
		self.conv_patch_representation = conv_patch_representation

		self.num_patches = int((img_dim // patch_dim) ** 2)
		self.seq_length = self.num_patches
		self.flatten_dim = 128 * num_channels

		self.CCOSS = CCOSS(
			channel=512,
			h=16,
			w=16,
			d_state=16,
			d_conv=4,
			mam_block=1
		)
		self.linear_encoding = nn.Linear(self.flatten_dim, self.embedding_dim)
		if self.conv_patch_representation:

			self.Conv_x = nn.Conv2d(
				256,
				512,  #512
				kernel_size=3,
				stride=1,
				padding=1
		    )

		self.bn = nn.BatchNorm2d(512)

		self.relu = nn.ReLU(inplace=True)



		#modulelist
		self.rgb_to_feature=ModuleList([from_rgb(32),from_rgb(64),from_rgb(128)])
		self.feature_to_rgb=ModuleList([to_rgb(32),to_rgb(64),to_rgb(128),to_rgb(256)])

		self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
		self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
		self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
		self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
		self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)

		self.Conv1=conv_block(self.in_ch, 16)
		self.Conv1_1 = conv_block(16, 32)
		self.Conv2 = conv_block(32, 32)
		self.Conv2_1 = conv_block(32, 64)
		self.Conv3 = conv_block(64,64)
		self.Conv3_1 = conv_block(64,128)
		self.Conv4 = conv_block(128,128)
		self.Conv4_1 = conv_block(128,256)
		self.Conv5 = conv_block(512,256)

		self.channel_mamba = nn.ModuleList([
			VSSBlock(
				hidden_dim=32,  # 匹配e1的32通道
				drop=0.,
				attn_drop_rate=0.,
				drop_path=0.1,
				norm_layer=nn.LayerNorm,
				d_state=16
			),
			VSSBlock(
				hidden_dim=64,  # 匹配e2的64通道
				drop=0.,
				attn_drop_rate=0.,
				drop_path=0.1,
				norm_layer=nn.LayerNorm,
				d_state=16
			),
			VSSBlock(
				hidden_dim=128,  # 匹配e3的128通道
				drop=0.,
				attn_drop_rate=0.,
				drop_path=0.1,
				norm_layer=nn.LayerNorm,
				d_state=16
			),
			VSSBlock(
				hidden_dim=256,  # 匹配e4的256通道
				drop=0.,
				attn_drop_rate=0.,
				drop_path=0.1,
				norm_layer=nn.LayerNorm,
				d_state=16
			)
		])
		self.msaa1 = MSAA(in_channels=64 + 128 + 256, out_channels=128)
		self.msaa2 = MSAA(in_channels=32 + 64 + 128, out_channels=64)
		self.msaa3 = MSAA(in_channels=128 + 256 + 256, out_channels=256)


		self.Up5 = up_conv(256, 256)
		self.coatt5 = CCA(F_g=256, F_x=256)
		self.Up_conv5 = conv_block(512, 256)
		self.Up_conv5_1 = conv_block(256, 256)
		self.eca5 = ECAAttention()

		self.Up4 = up_conv(256, 128)
		self.coatt4 = CCA(F_g=128, F_x=128)
		self.Up_conv4 = conv_block(256, 128)
		self.Up_conv4_1 = conv_block(128, 128)
		self.eca6 = ECAAttention()

		self.Up3 = up_conv(128, 64)
		self.coatt3 = CCA(F_g=64, F_x=64)
		self.Up_conv3 = conv_block(128, 64)
		self.Up_conv3_1 = conv_block(64, 64)
		self.eca7 = ECAAttention()

		self.Up2 = up_conv(64, 32)
		self.coatt2 = CCA(F_g=32, F_x=32)
		self.Up_conv2 = conv_block(64, 32)
		self.Up_conv2_1 = conv_block(32, 32)
		self.eca8 = ECAAttention()

		self.Conv = nn.Conv2d(32, self.out_ch, kernel_size=1, stride=1, padding=0)
		self.ecas = ModuleList([
			ECAAttention(),
			ECAAttention(),
			ECAAttention(),
			ECAAttention()
		])
		self.msaa_bottleneck = MSAA(in_channels=256 + 256 + 128, out_channels=256)#WATER的 的MSAA模块

	def reshape_output(self,x):
		x = x.view(
			x.size(0),
			int(self.img_dim / self.patch_dim),
			int(self.img_dim / self.patch_dim),
			self.embedding_dim,
			)#B,16,16,512
		x = x.permute(0, 3, 1, 2).contiguous()

		return x

	def forward(self, x):
		output=[]
		x_1=self.Maxpool(x)
		x_2=self.Maxpool(x_1)
		x_3=self.Maxpool(x_2)

		e1 = self.Conv1(x)
		e1 = self.Conv1_1(e1)
		e2 = self.Maxpool1(e1)

		x_1=self.rgb_to_feature[0](x_1)
		e2=x_1+e2
		e2 = self.Conv2(e2)
		e2 = self.Conv2_1(e2)
		e3 = self.Maxpool2(e2)

		x_2=self.rgb_to_feature[1](x_2)
		e3=x_2+e3
		e3 = self.Conv3(e3)
		e3 = self.Conv3_1(e3)
		e4 = self.Maxpool3(e3)

		x_3=self.rgb_to_feature[2](x_3)
		e4=x_3+e4
		e4 = self.Conv4(e4)
		e4 = self.Conv4_1(e4)
		e5 = self.Maxpool4(e4)

		features = [e1, e2, e3, e4]

		# 对每个尺度单独处理
		for i in range(4):
			feat = features[i].permute(0, 2, 3, 1)
			feat = self.channel_mamba[i](feat)
			features[i] = feat.permute(0, 3, 1, 2)

		e1, e2, e3, e4 = features

		e2_down = F.interpolate(e2, size=e3.shape[2:], mode='bilinear', align_corners=False)
		e4_up = F.interpolate(e4, size=e3.shape[2:], mode='bilinear', align_corners=False)
		e3 = self.msaa1(e3, e4_up, e2_down)
		e3 = self.ecas[2](e3)
		e1_down = F.interpolate(e1, size=e2.shape[2:], mode='bilinear', align_corners=False)
		e3_up = F.interpolate(e3, size=e2.shape[2:], mode='bilinear', align_corners=False)
		e2 = self.msaa2(e2, e3_up, e1_down)
		e2 = self.ecas[1](e2)
		target_hw = e4.shape[2:]
		e3_to_e4 = F.interpolate(e3, size=target_hw, mode='bilinear', align_corners=False)  # e3 ↓ 到 e4
		e5_to_e4 = F.interpolate(e5, size=target_hw, mode='bilinear', align_corners=False)  # e5 ↑ 到 e4
		e4 = self.msaa3(e4, e5_to_e4, e3_to_e4)
		e4 = self.ecas[3](e4)  # 复用 e4 对应的 ECA

		residual = e5
		e4_down_16 = F.interpolate(e4, size=e5.shape[2:], mode='bilinear', align_corners=False)
		e3_down_16 = F.interpolate(e3, size=e5.shape[2:], mode='bilinear', align_corners=False)

		e5 = self.msaa_bottleneck(e5, e4_down_16, e3_down_16)

		e5 = self.Conv_x(e5)  # [B, 512, 16, 16]

		e5 = self.bn(e5)
		e5 = self.relu(e5)

		e5 = self.ta_pre(e5)

		e5 = self.CCOSS(e5)
		e5 = self.Conv5(e5)
		e5 = e5 + residual


		d5 = self.Up5(e5)
		e4_att = self.coatt5(g=d5, x=e4)
		d5 = torch.cat((e4_att, d5), dim=1)
		d5 = self.Up_conv5(d5)
		d5 = self.Up_conv5_1(d5)
		d5 = self.eca5(d5)
		out3=self.feature_to_rgb[3](d5)
		output.append(out3)
		d4 = self.Up4(d5)
		e3_att = self.coatt4(g=d4, x=e3)
		d4 = torch.cat((e3_att, d4), dim=1)
		d4 = self.Up_conv4(d4)
		d4 = self.Up_conv4_1(d4)
		d4 = self.eca6(d4)
		out2=self.feature_to_rgb[2](d4)
		output.append(out2)
		d3 = self.Up3(d4)
		e2_att = self.coatt3(g=d3, x=e2)
		d3 = torch.cat((e2_att, d3), dim=1)
		d3 = self.Up_conv3(d3)
		d3 = self.Up_conv3_1(d3)
		d3 = self.eca7(d3)
		out1=self.feature_to_rgb[1](d3)
		output.append(out1)
		d2 = self.Up2(d3)
		e1_att = self.coatt2(g=d2, x=e1)
		d2 = torch.cat((e1_att, d2), dim=1)
		d2 = self.Up_conv2(d2)
		d2 = self.Up_conv2_1(d2)
		d2 = self.eca8(d2)
		out0=self.feature_to_rgb[0](d2)
		output.append(out0)

		return output




class Discriminator(nn.Module):
    def __init__(self, in_channels=3,use_eql=True):
        super(Discriminator, self).__init__()
        self.use_eql=use_eql
        self.in_channels=in_channels

        self.rgb_to_feature1=ModuleList([from_rgb(32),from_rgb(64),from_rgb(128)])
        self.rgb_to_feature2=ModuleList([from_rgb(32),from_rgb(64),from_rgb(128)])


        self.layer=_equalized_conv2d(self.in_channels*2, 64, (1, 1), bias=True)

        self.pixNorm = PixelwiseNorm()

        self.lrelu = LeakyReLU(0.2)

        self.layer0=DisGeneralConvBlock(64,64,use_eql=self.use_eql)

        self.layer1=DisGeneralConvBlock(128,128,use_eql=self.use_eql)

        self.layer2=DisGeneralConvBlock(256,256,use_eql=self.use_eql)

        self.layer3=DisGeneralConvBlock(512,512,use_eql=self.use_eql)

        self.layer4=DisFinalBlock(512,use_eql=self.use_eql)


    def forward(self, img_A, inputs):
        x=torch.cat((img_A[3], inputs[3]), 1)
        y = self.pixNorm(self.lrelu(self.layer(x)))

        y=self.layer0(y)

        x1=self.rgb_to_feature1[0](img_A[2])
        x2=self.rgb_to_feature2[0](inputs[2])
        x=torch.cat((x1,x2),1)
        y=torch.cat((x,y),1)
        y=self.layer1(y)

        x1=self.rgb_to_feature1[1](img_A[1])
        x2=self.rgb_to_feature2[1](inputs[1])
        x=torch.cat((x1,x2),1)
        y=torch.cat((x,y),1)
        y=self.layer2(y)

        x1=self.rgb_to_feature1[2](img_A[0])
        x2=self.rgb_to_feature2[2](inputs[0])
        x=torch.cat((x1,x2),1)
        y=torch.cat((x,y),1)
        y=self.layer3(y)

        y=self.layer4(y)

        return y


if __name__ == "__main__":
    generator = Generator().forward(x=torch.randn(1, 3, 224, 224))


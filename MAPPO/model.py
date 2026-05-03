import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from supersuit import color_reduction_v0, frame_stack_v1, resize_v1
from torch.distributions.categorical import Categorical
from pettingzoo.butterfly import pistonball_v6

class MAPPOAgent(nn.Module):
    def __init__(self, num_actions, num_agents,stack_size):#stack_size表示每个智能体观察到的帧数
        super().__init__()
        #  Actor 部分
        self.actor_network = nn.Sequential(
            self._layer_init(nn.Conv2d(4, 32, 3, padding=1)),#Conv2d(in_channels, out_channels, kernel_size),格式是(batch,channels,height,width)
            #in_channels=单帧通道数*stack_size=4,这里是灰度图，所以单帧通道数是1，乘以stack_size就是4
            nn.MaxPool2d(2),#kernel_size=2*2,stide=2,表示2*2搜索然后取4个数里面的最大值，导致的结果就是高宽减半（标准减半下采样，奇数向下取整）
            nn.ReLU(),#max(0,x)
            self._layer_init(nn.Conv2d(32, 64, 3, padding=1)),
            nn.MaxPool2d(2),
            nn.ReLU(),
            self._layer_init(nn.Conv2d(64, 128, 3, padding=1)),
            nn.MaxPool2d(2),
            nn.ReLU(),#以上是backbone提取特征部分，下面是neck部分
            nn.Flatten(),#格式是(batch,channels*height*width),nn.Flatten(start_dim=1, end_dim=-1)从第1维开始展平到最后一维
            self._layer_init(nn.Linear(128 * 8 * 8, 512)),#8192->512的全连接层,也可以得知flatten的channels=128,height=8,width=8，原始图像必然是64*64
            nn.ReLU(),
        )
        self.actor_head = self._layer_init(nn.Linear(512, num_actions), std=0.01)#最后的动作输出层，512->num_actions,std=0.01表示权重初始化的标准差(缩放因子)

        #  Critic 部分
        self.critic_network = nn.Sequential(
            # ↓↓↓↓↓↓ 输入通道变成 4 * num_agents ↓↓↓↓↓↓
            self._layer_init(nn.Conv2d(4 * num_agents, 32, 3, padding=1)),
            # ↑↑↑↑↑↑ 比如 20 个智能体，这里就是 80 ↑↑↑↑↑↑
            # 下面的结构和 Actor 保持一致即可
            nn.MaxPool2d(2),
            nn.ReLU(),
            self._layer_init(nn.Conv2d(32, 64, 3, padding=1)),
            nn.MaxPool2d(2),
            nn.ReLU(),
            self._layer_init(nn.Conv2d(64, 128, 3, padding=1)),
            nn.MaxPool2d(2),
            nn.ReLU(),
            nn.Flatten(),
            self._layer_init(nn.Linear(128 * 8 * 8, 512)),
            nn.ReLU(),
        )
        # 512 -> 1 的输出层，输出状态价值（标量）
        self.critic_head = self._layer_init(nn.Linear(512, 1))

    def _layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        # 定义一个初始化函数，用于初始化神经网络层的权重和偏置
        torch.nn.init.orthogonal_(layer.weight, std)#正交矩阵，计算之后长度不变，角度不变，不会变形，只会旋转,W=gain*Q,Q是正交矩阵
        torch.nn.init.constant_(layer.bias, bias_const)#用bias_const填充layer.bias
        return layer
        """ get_value是用来计算critic的状态价值也是为了之后算advantage优势函数用的，
        而底下得到的get_action_and_value是用来计算自己的hidden，actor是为了决定动作，而critic是为了预测分数"""
    def get_value(self, global_x):
        # global_x 是拼接后的全局观察,只用来计算 Critic 的 value，不加action方便直接应用在GASE算下一个状态的value上
        return self.critic_head(self.critic_network(global_x / 255.0))

    def get_action_and_value(self, x, global_x, action=None):
        hidden_actor = self.actor_network(x / 255.0)
        hidden_critic = self.critic_network(global_x / 255.0)
        logits = self.actor_head(hidden_actor)#对每个动作打分
        value = self.critic_head(hidden_critic)
        probs = Categorical(logits=logits)#内部执行了softmax操作，得到每个动作的概率分布
        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), value

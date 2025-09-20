import torch
import torch.nn.functional as F


def client_loss(shared_output, personalized_output, labels, weights, lambda_penalty, shared_params, global_params):
    """
    客户端的损失函数：
    - weights: 由门控网络生成的权重，决定共享网络和个性化网络的加权输出。
    - lambda_penalty: 惩罚项的系数，用于计算共享网络与全局网络之间的差异。
    - shared_params: 当前客户端共享网络的参数。
    - global_params: 服务器端的全局网络参数。

    返回：
    - loss: 计算的损失值（包括交叉熵和惩罚项）。
    """
    # 交叉熵损失（与客户端输出的混合输出进行比较）
    fused_output = F.softmax(
        weights[:, 0].unsqueeze(1) * shared_output + weights[:, 1].unsqueeze(1) * personalized_output, dim=1)
    loss = F.cross_entropy(fused_output, labels)

    # 计算共享网络和全局网络之间的差异作为惩罚项
    penalty = torch.norm(shared_params - global_params, p=2)

    # 最终损失：交叉熵损失 + 惩罚项
    total_loss = loss + lambda_penalty * penalty
    return total_loss

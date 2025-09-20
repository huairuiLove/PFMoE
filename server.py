# server.py
import copy
import torch
from typing import List, Dict, Any, Tuple
from model import Paderborn1DNet
from utils_comm import (
    average_state_dicts,
    state_dict_l2_sq,
    to_cpu_state_dict,
)

class Server:
    def __init__(self,
                 device: str = "cpu",
                 in_channels: int = 1,
                 input_length: int = 2800,
                 num_classes: int = 3,
                 fc_hidden: int = 256,
                 dropout_p: float = 0.5,
                 lambda_penalty: float = 1.0,
                 global_lr: float = 1.0):
        """
        lambda_penalty: 用于日志/权重调节的惩罚系数（对Θ的最优解仍为加权平均）
        global_lr: 服务器更新步长，1.0等价于直接替换为加权平均；<1.0 则做部分更新
        """
        self.device = torch.device(device)
        self.global_net = Paderborn1DNet(in_channels, input_length, num_classes,
                                         fc_hidden, dropout_p).to(self.device)
        self.lambda_penalty = lambda_penalty
        self.global_lr = global_lr

    def get_global_shared_state(self) -> Dict[str, torch.Tensor]:
        return to_cpu_state_dict(self.global_net.state_dict())

    def update_global(self, client_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        client_reports: 每个元素包含
            - 'shared_state'  (客户端本地 shared 的 state_dict，已训练后的 θ_t)
            - 'num_examples'  (用于加权)
            - 'avg_ce_loss'   (仅日志)
        返回：包含一些日志数值
        """
        if len(client_reports) == 0:
            return {"info": "no client reports"}

        # 当前全局参数（Θ_t）
        prev_global = to_cpu_state_dict(self.global_net.state_dict())

        # 聚合（FedAvg，加权平均）
        states = [rep["shared_state"] for rep in client_reports]
        weights = [max(1, int(rep["num_examples"])) for rep in client_reports]
        avg_state = average_state_dicts(states, weights)  # 最小化 Σ w_i ||θ_i - Θ||^2 的最优解

        # 可选：部分更新（动量式）
        new_state = {}
        for k in prev_global.keys():
            new_state[k] = (1 - self.global_lr) * prev_global[k] + self.global_lr * avg_state[k]

        # 统计惩罚项（仅日志/监控；理论上此项定义在 server 端目标中）
        penalties = []
        for rep in client_reports:
            penalties.append(self.lambda_penalty * state_dict_l2_sq(rep["shared_state"], prev_global))
        avg_ce = sum(rep["avg_ce_loss"] for rep in client_reports) / len(client_reports)
        avg_penalty = sum(penalties) / len(penalties)

        # 应用更新
        self.global_net.load_state_dict(new_state, strict=True)

        return {
            "avg_client_ce": float(avg_ce),
            "avg_penalty_lambda_l2": float(avg_penalty),
            "num_clients": len(client_reports),
        }

    def save_global(self, path: str):
        """保存服务器的全局 shared 网络到文件"""
        torch.save({"global_shared": to_cpu_state_dict(self.global_net.state_dict())}, path)
# utils_comm.py
import copy
import torch
from typing import Dict, List

def to_cpu_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}

def to_device_state_dict(sd: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in sd.items()}

def clone_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in sd.items()}

def average_state_dicts(state_dicts: List[Dict[str, torch.Tensor]],
                        weights: List[int]) -> Dict[str, torch.Tensor]:
    assert len(state_dicts) == len(weights) and len(state_dicts) > 0
    total_w = float(sum(weights))
    keys = state_dicts[0].keys()
    avg = {}
    for k in keys:
        acc = None
        for sd, w in zip(state_dicts, weights):
            val = sd[k].float() * (w / total_w)
            acc = val if acc is None else acc + val
        avg[k] = acc
    return avg

def state_dict_l2_sq(a: Dict[str, torch.Tensor],
                     b: Dict[str, torch.Tensor]) -> torch.Tensor:
    """ ∥a - b∥_2^2 over all params (on CPU tensors). """
    s = 0.0
    for k in a.keys():
        da = a[k].float()
        db = b[k].float()
        diff = (da - db).view(-1)
        s += torch.dot(diff, diff).item()
    return torch.tensor(s, dtype=torch.float32)

def pack_client_report(shared_state: Dict[str, torch.Tensor],
                       num_examples: int,
                       avg_ce_loss: float) -> Dict:
    return {
        "shared_state": to_cpu_state_dict(shared_state),
        "num_examples": int(num_examples),
        "avg_ce_loss": float(avg_ce_loss),
    }

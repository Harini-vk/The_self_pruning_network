from models.prunable_layer import PrunableLinear
import torch



def sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gate_values()
            loss += torch.mean(gates)
    return loss


def calculate_sparsity(model, threshold=1e-2):
    total = 0
    pruned = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gate_values()
            total += gates.numel()
            pruned += (gates < threshold).sum().item()

    return (pruned / total) * 100
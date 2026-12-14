import torch

def setup_source(model):
    """Set up the source model without any adaptation."""
    model.eval()
    return torch.no_grad()(model)

"""
SelectiveAnchoredPPO: AnchoredPPO variant that excludes specific input
dimensions from the anchor loss, allowing the model to freely learn new
observation features while keeping existing weights stable.
"""
import torch as th
from pipeline_runs.anchored_ppo import AnchoredPPO


class SelectiveAnchoredPPO(AnchoredPPO):
    def __init__(self, *args, free_input_dims=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.free_input_dims = free_input_dims or []
        self._input_layer_names = [
            "mlp_extractor.policy_net.0.weight",
            "mlp_extractor.value_net.0.weight",
        ]

    def _anchor_loss(self) -> th.Tensor:
        if self._anchor_params is None:
            return th.tensor(0.0, device=self.device)

        # For input layers, zero out anchor diff on free dims
        # by copying current weights into anchor for those columns
        if self.free_input_dims:
            with th.no_grad():
                for name in self._input_layer_names:
                    if name in self._anchor_params:
                        current = dict(self.policy.named_parameters())[name]
                        for dim in self.free_input_dims:
                            self._anchor_params[name][:, dim] = current[:, dim].detach()

        loss = sum(
            (param - self._anchor_params[name]).pow(2).sum()
            for name, param in self.policy.named_parameters()
            if name in self._anchor_params
        )
        return loss

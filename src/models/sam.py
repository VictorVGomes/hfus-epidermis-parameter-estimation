"""Sharpness-Aware Minimization (SAM) optimizer.

Reference:
    Foret et al., "Sharpness-Aware Minimization for Efficiently Improving
    Generalization", ICLR 2021. https://arxiv.org/abs/2010.01412

Usage in a training loop::

    optimizer = SAM(model.parameters(), torch.optim.AdamW, rho=0.05, lr=5e-4)

    # First pass — gradient at current weights w
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.first_step(zero_grad=True)

    # Second pass — gradient at perturbed weights w + e(w)
    criterion(model(x), y).backward()
    optimizer.second_step(zero_grad=True)

When used with PyTorch Lightning, set ``automatic_optimization = False`` in
your ``LightningModule`` and call the two steps manually inside
``training_step``.
"""

import torch


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization optimizer.

    Wraps a base optimizer and briefly perturbs weights toward the local
    sharpness maximum before computing the true gradient update.  This
    drives the model toward flatter loss basins and improves generalization,
    especially on small datasets like medical imaging corpora.

    Each training step requires **two** forward-backward passes:

    1. Compute loss at ``w``, backprop, call :meth:`first_step` to perturb.
    2. Re-compute loss at ``w + e(w)``, backprop, call :meth:`second_step`
       to restore original weights and apply the base optimizer update.

    The perturbation is::

        e(w) = rho * g / ||g||        (standard SAM)
        e(w) = rho * |w| * g / ||g|| (Adaptive SAM, ``adaptive=True``)

    Attributes:
        base_optimizer: The wrapped optimizer instance (e.g. AdamW, SGD).
        rho: Perturbation radius.  Larger → flatter minima, more compute.
        adaptive: Whether to use element-wise weight scaling (Adaptive SAM).
    """

    def __init__(
        self,
        params,
        base_optimizer: type,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs,
    ) -> None:
        """Initialise SAM.

        Args:
            params: Iterable of parameters or parameter groups.
            base_optimizer: Base optimizer *class* (e.g. ``torch.optim.AdamW``).
            rho: Neighbourhood radius for the perturbation step (default: 0.05).
                 Typical range: 0.01–0.2.  Larger values find flatter minima
                 but increase compute and can destabilise training.
            adaptive: If ``True``, scale the perturbation element-wise by
                      ``|w|`` (Adaptive SAM).  More stable for architectures
                      with highly varying parameter magnitudes.
            **kwargs: Forwarded verbatim to ``base_optimizer`` (e.g. ``lr``,
                      ``weight_decay``, ``eps``).
        """
        if rho < 0:
            raise ValueError(f"rho must be non-negative, got {rho}")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        # Share param_groups so LR-scheduler updates propagate automatically.
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        """Perturb weights to the local sharpness maximum.

        Computes the normalised gradient perturbation ``e(w)`` and adds it
        to every parameter, saving the original value in ``state[p]["old_p"]``.

        Args:
            zero_grad: Zero parameter gradients after the perturbation.
        """
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (
                    (torch.pow(p, 2) if group["adaptive"] else 1.0)
                    * p.grad
                    * scale.to(p)
                )
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        """Restore original weights and apply the base optimizer update.

        Reverts every parameter to the value saved by :meth:`first_step`,
        then delegates to ``base_optimizer.step()`` using the gradients
        computed on the perturbed weights.

        Args:
            zero_grad: Zero parameter gradients after the update.
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure=None):
        """Not supported — SAM requires a manual two-step loop.

        Raises:
            NotImplementedError: Always.  Use :meth:`first_step` /
                :meth:`second_step` instead.
        """
        raise NotImplementedError(
            "SAM does not support the standard .step() interface.  "
            "Call optimizer.first_step() then optimizer.second_step()."
        )

    def _grad_norm(self) -> torch.Tensor:
        """Compute the global L2 norm of all parameter gradients."""
        device = self.param_groups[0]["params"][0].device
        norms = [
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad)
            .norm(p=2)
            .to(device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        return torch.norm(torch.stack(norms), p=2)

    def load_state_dict(self, state_dict: dict) -> None:
        """Load optimizer state, keeping param_groups in sync with base optimizer."""
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups

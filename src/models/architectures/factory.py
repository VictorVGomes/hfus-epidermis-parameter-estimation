"""Registry for Model Classes"""

from dataclasses import dataclass, field

import torch.nn as nn


@dataclass
class Registry:
    classes: dict[str, type[nn.Module]] = field(default_factory=dict)

    def __call__(self, _class: type[nn.Module]) -> type[nn.Module]:
        assert issubclass(_class, nn.Module), (
            f"Class {_class.__name__} must be a nn.Module subclass."
        )
        class_name = _class.__name__
        self.classes[class_name] = _class
        return _class

    def __iter__(self):  # type: ignore[override]
        return iter(self.classes)

    def __getitem__(self, class_name: str) -> type[nn.Module]:
        return self.classes[class_name]


REG = Registry()

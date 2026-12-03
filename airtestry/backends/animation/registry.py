"""Registry for discovering and instantiating 3D animation model backends."""

from __future__ import annotations

from typing import Type

from airtestry.backends.animation.base import BaseAnimationModel


class AnimationRegistry:
    """Central registry of available animation model classes."""

    _models: dict[str, Type[BaseAnimationModel]] = {}

    @classmethod
    def register(cls, model_cls: Type[BaseAnimationModel]) -> Type[BaseAnimationModel]:
        """Decorator to register a BaseAnimationModel subclass."""
        if not model_cls.model_id:
            raise ValueError(f"{model_cls.__name__} must define a non-empty 'model_id'.")
        cls._models[model_cls.model_id] = model_cls
        return model_cls

    @classmethod
    def list_models(cls) -> list[Type[BaseAnimationModel]]:
        """Return all registered animation model classes in registration order."""
        return list(cls._models.values())

    @classmethod
    def get(cls, model_id: str) -> Type[BaseAnimationModel]:
        """Look up a registered model class by model_id."""
        if model_id not in cls._models:
            raise KeyError(f"Unknown animation model '{model_id}'.")
        return cls._models[model_id]

    @classmethod
    def create(cls, model_id: str) -> BaseAnimationModel:
        """Instantiate a registered animation model by model_id."""
        return cls.get(model_id)()

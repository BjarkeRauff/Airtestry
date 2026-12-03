"""Registry for discovering and instantiating image diffusion backends."""

from __future__ import annotations

from typing import Type

from airtestry.backends.imagediffusion.base import BaseImageDiffusionModel


class ImageDiffusionRegistry:
    """Central registry for all registered image diffusion models."""

    _models: dict[str, Type[BaseImageDiffusionModel]] = {}

    @classmethod
    def register(
        cls, model_cls: Type[BaseImageDiffusionModel]
    ) -> Type[BaseImageDiffusionModel]:
        """Register a ``BaseImageDiffusionModel`` subclass. Can be used as a decorator."""
        if not issubclass(model_cls, BaseImageDiffusionModel):
            raise TypeError(f"{model_cls!r} must inherit from BaseImageDiffusionModel")

        model_id = model_cls.model_id.strip()
        if not model_id:
            raise ValueError(f"{model_cls.__name__} must define a non-empty 'model_id'")

        cls._models[model_id] = model_cls
        return model_cls

    @classmethod
    def get_models(cls) -> list[Type[BaseImageDiffusionModel]]:
        """Return registered model classes ordered by ``model_order`` then name."""
        return sorted(
            cls._models.values(),
            key=lambda m: (m.model_order, m.display_name.lower()),
        )

    @classmethod
    def get_model(cls, model_id: str) -> Type[BaseImageDiffusionModel] | None:
        """Look up a registered model class by ``model_id``."""
        return cls._models.get(model_id)

    @classmethod
    def clear(cls) -> None:
        """Clear all registered models (useful for unit tests)."""
        cls._models.clear()

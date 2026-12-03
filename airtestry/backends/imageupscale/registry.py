"""Registry for discovering and instantiating image upscale backends."""

from __future__ import annotations

from typing import Type

from airtestry.backends.imageupscale.base import BaseImageUpscaleModel


class ImageUpscaleRegistry:
    """Central registry for all registered image upscaling models."""

    _models: dict[str, Type[BaseImageUpscaleModel]] = {}

    @classmethod
    def register(
        cls, model_cls: Type[BaseImageUpscaleModel]
    ) -> Type[BaseImageUpscaleModel]:
        """Register a ``BaseImageUpscaleModel`` subclass. Can be used as a decorator."""
        if not issubclass(model_cls, BaseImageUpscaleModel):
            raise TypeError(f"{model_cls!r} must inherit from BaseImageUpscaleModel")

        model_id = model_cls.model_id.strip()
        if not model_id:
            raise ValueError(f"{model_cls.__name__} must define a non-empty 'model_id'")

        cls._models[model_id] = model_cls
        return model_cls

    @classmethod
    def get_models(cls) -> list[Type[BaseImageUpscaleModel]]:
        """Return registered upscaler classes ordered by ``model_order`` then name."""
        return sorted(
            cls._models.values(),
            key=lambda m: (m.model_order, m.display_name.lower()),
        )

    @classmethod
    def get_model(cls, model_id: str) -> Type[BaseImageUpscaleModel] | None:
        """Look up a registered upscaler class by ``model_id``."""
        return cls._models.get(model_id)

    @classmethod
    def clear(cls) -> None:
        """Clear all registered models (useful for unit tests)."""
        cls._models.clear()

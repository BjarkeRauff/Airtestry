"""Registry for discovering and instantiating 3D geometry backends."""

from __future__ import annotations

from typing import Type

from airtestry.backends.geometry.base import BaseGeometryModel


class GeometryRegistry:
    """Central registry for all registered geometry estimation models."""

    _models: dict[str, Type[BaseGeometryModel]] = {}

    @classmethod
    def register(cls, model_cls: Type[BaseGeometryModel]) -> Type[BaseGeometryModel]:
        if not issubclass(model_cls, BaseGeometryModel):
            raise TypeError(f"{model_cls!r} must inherit from BaseGeometryModel")

        model_id = model_cls.model_id.strip()
        if not model_id:
            raise ValueError(f"{model_cls.__name__} must define a non-empty 'model_id'")

        cls._models[model_id] = model_cls
        return model_cls

    @classmethod
    def get_models(cls) -> list[Type[BaseGeometryModel]]:
        return sorted(
            cls._models.values(),
            key=lambda m: (m.model_order, m.display_name.lower()),
        )

    @classmethod
    def get_model(cls, model_id: str) -> Type[BaseGeometryModel] | None:
        return cls._models.get(model_id)

    @classmethod
    def clear(cls) -> None:
        cls._models.clear()

"""Registry for discovering and instantiating motion capture backends."""

from __future__ import annotations

from typing import Type

from airtestry.backends.mocap.base import BaseMocapModel


class MocapRegistry:
    """Central registry of available motion capture model classes."""

    _models: dict[str, Type[BaseMocapModel]] = {}

    @classmethod
    def register(cls, model_cls: Type[BaseMocapModel]) -> Type[BaseMocapModel]:
        if not model_cls.model_id:
            raise ValueError(f"{model_cls.__name__} must define a non-empty 'model_id'.")
        cls._models[model_cls.model_id] = model_cls
        return model_cls

    @classmethod
    def list_models(cls) -> list[Type[BaseMocapModel]]:
        return list(cls._models.values())

    @classmethod
    def get(cls, model_id: str) -> Type[BaseMocapModel]:
        if model_id not in cls._models:
            raise KeyError(f"Unknown mocap model '{model_id}'.")
        return cls._models[model_id]

    @classmethod
    def create(cls, model_id: str) -> BaseMocapModel:
        return cls.get(model_id)()

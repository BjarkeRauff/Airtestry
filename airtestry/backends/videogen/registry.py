"""Registry for discovering and instantiating video generation backends."""

from __future__ import annotations

from typing import Type

from airtestry.backends.videogen.base import BaseVideoGenModel


class VideoGenRegistry:
    """Central registry of available video generation model classes."""

    _models: dict[str, Type[BaseVideoGenModel]] = {}

    @classmethod
    def register(cls, model_cls: Type[BaseVideoGenModel]) -> Type[BaseVideoGenModel]:
        if not model_cls.model_id:
            raise ValueError(f"{model_cls.__name__} must define a non-empty 'model_id'.")
        cls._models[model_cls.model_id] = model_cls
        return model_cls

    @classmethod
    def list_models(cls) -> list[Type[BaseVideoGenModel]]:
        return list(cls._models.values())

    @classmethod
    def get(cls, model_id: str) -> Type[BaseVideoGenModel]:
        if model_id not in cls._models:
            raise KeyError(f"Unknown video generation model '{model_id}'.")
        return cls._models[model_id]

    @classmethod
    def create(cls, model_id: str) -> BaseVideoGenModel:
        return cls.get(model_id)()

from typing import Dict, Any, Callable, TypeVar, Generic, Optional, List
import logging

T = TypeVar("T")

class BaseRegistry(Generic[T]):
    """
    A generic registry for storing and retrieving named objects (functions, classes).
    """
    def __init__(self, name: str):
        self.name = name
        self._registry: Dict[str, T] = {}
        self.logger = logging.getLogger(f"hytom.registry.{name}")

    def register(self, key: str, value: Optional[T] = None) -> Callable[[T], T]:
        """
        Register an object under a specific key.
        Can be used as a decorator or a direct function call.
        """
        def decorator(obj: T) -> T:
            normalized_key = key.upper()
            if normalized_key in self._registry:
                self.logger.warning(f"Overwriting existing entry '{normalized_key}' in registry '{self.name}'")
            self._registry[normalized_key] = obj
            return obj

        if value is None:
            return decorator
        return decorator(value)

    def get(self, key: str) -> T:
        """
        Retrieve an object by its key (case-insensitive).
        """
        normalized_key = key.upper()
        if normalized_key not in self._registry:
            available = ", ".join(self.list_available())
            raise ValueError(f"Key '{key}' not found in registry '{self.name}'. Available: [{available}]")
        return self._registry[normalized_key]

    def list_available(self) -> List[str]:
        """
        List all registered keys.
        """
        return list(self._registry.keys())

    def __contains__(self, key: str) -> bool:
        return key.upper() in self._registry

# Specialized Registry for Materials
material_registry = BaseRegistry[Callable]("MaterialModel")

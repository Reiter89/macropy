"""Internal registry for explicit economic indicator calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from macropy.exceptions import MacroPyError, ModelError


@dataclass
class FunctionSpec:
    """Specification for a registered economic indicator method."""

    name: str
    required_fields: List[str]
    optional_fields: List[str]
    description: str
    interpretation: str
    category: str
    function: Callable
    complexity: str = "basic"  # basic | intermediate | advanced


class FunctionRegistry:
    """Registry for managing economic indicator functions and their requirements."""

    def __init__(self) -> None:
        self.functions: Dict[str, FunctionSpec] = {}
        self.categories: Dict[str, List[str]] = {}

    def register(
        self,
        name: str,
        required_fields: List[str],
        optional_fields: List[str],
        description: str,
        interpretation: str,
        category: str,
        function: Callable,
        complexity: str = "basic",
    ) -> None:
        """Register a economic indicator method."""
        spec = FunctionSpec(
            name=name,
            required_fields=required_fields,
            optional_fields=optional_fields,
            description=description,
            interpretation=interpretation,
            category=category,
            function=function,
            complexity=complexity,
        )
        self.functions[name] = spec
        self.categories.setdefault(category, []).append(name)

    def get_function_spec(self, name: str) -> Optional[FunctionSpec]:
        return self.functions.get(name)

    def get_registered_methods(self) -> Dict[str, FunctionSpec]:
        """Return a copy of the registered functions dict (name → FunctionSpec)."""
        return dict(self.functions)

    def get_all_functions(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {
                "required_fields": spec.required_fields,
                "optional_fields": spec.optional_fields,
                "description": spec.description,
                "interpretation": spec.interpretation,
                "category": spec.category,
                "complexity": spec.complexity,
            }
            for name, spec in self.functions.items()
        }

    def get_functions_by_category(self, category: str) -> Dict[str, Dict[str, Any]]:
        if category not in self.categories:
            return {}
        all_funcs = self.get_all_functions()
        return {
            name: all_funcs[name]
            for name in self.categories[category]
            if name in self.functions
        }

    def find_applicable_functions(
        self, available_fields: set
    ) -> Dict[str, FunctionSpec]:
        """Return methods whose required fields are all present."""
        return {
            name: spec
            for name, spec in self.functions.items()
            if set(spec.required_fields).issubset(available_fields)
        }

    def get_missing_fields_report(self, available_fields: set) -> Dict[str, List[str]]:
        """For each locked method, list the missing required fields."""
        return {
            name: sorted(set(spec.required_fields) - available_fields)
            for name, spec in self.functions.items()
            if not set(spec.required_fields).issubset(available_fields)
        }

    def get_categories(self) -> List[str]:
        return list(self.categories.keys())


def safe_calculate(func: Callable, *args: Any, **kwargs: Any) -> Any:
    """Execute a calculation and make expected numeric failures explicit.

    Package analysis errors retain their original type. Expected failures at
    the numeric boundary are wrapped with context and chaining; unexpected
    exceptions (for example ``AttributeError`` caused by a defect) propagate.
    """
    try:
        return func(*args, **kwargs)
    except MacroPyError:
        raise
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        name = getattr(func, "__name__", type(func).__name__)
        raise ModelError(f"Economic calculation '{name}' failed") from exc


def validate_fields(data: Dict[str, Any], required_fields: List[str]) -> bool:
    """Return True if all required_fields are present and non-None in *data*."""
    return all(field in data and data[field] is not None for field in required_fields)


__all__ = ["FunctionSpec", "FunctionRegistry", "safe_calculate", "validate_fields"]

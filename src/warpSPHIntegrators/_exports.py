"""Shared module hooks for package-owned lazy exports."""

from importlib import import_module


def lazy_exports(namespace, exports):
    def get_export(name):
        if name not in exports:
            raise AttributeError(name)
        module, attribute = exports[name]
        value = getattr(import_module(module), attribute)
        namespace[name] = value
        return value

    def list_exports():
        return sorted(namespace.keys() | exports.keys())

    return get_export, list_exports

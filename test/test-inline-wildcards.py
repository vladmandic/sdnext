#!/usr/bin/env python
"""Offline tests for file-wildcard line selection.

Usage:
    python test/test-file-wildcards.py
"""

import importlib.util
import logging
import os
import sys
import types


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_styles():
    modules = types.ModuleType("modules")
    modules.__path__ = [os.path.join(ROOT, "modules")]
    sys.modules["modules"] = modules
    for name in ("files_cache", "shared", "infotext", "sd_models", "sd_vae"):
        setattr(modules, name, types.ModuleType(f"modules.{name}"))

    concurrency = types.ModuleType("modules.concurrency")
    concurrency.get_executor = lambda *args, **kwargs: None
    sys.modules["modules.concurrency"] = concurrency

    logger_module = types.ModuleType("modules.logger")
    logger_module.log = logging.getLogger("wildcard-test")
    sys.modules["modules.logger"] = logger_module

    spec = importlib.util.spec_from_file_location(
        "modules.styles", os.path.join(ROOT, "modules", "styles.py")
    )
    styles = importlib.util.module_from_spec(spec)
    sys.modules["modules.styles"] = styles
    spec.loader.exec_module(styles)
    return styles


def main():
    styles = load_styles()

    line = "forest, cabin, {morning|evening}, {rainy|misty}"
    for _ in range(20):
        result = styles.select_file_wildcard_choice(line)
        assert result.startswith("forest, cabin, ")
        assert "{morning|" not in result
        assert "{rainy|" not in result
        assert any(token in result for token in ("morning", "evening"))
        assert any(token in result for token in ("rainy", "misty"))

    for _ in range(20):
        assert styles.select_file_wildcard_choice("forest|cabin") in {
            "forest",
            "cabin",
        }

    for _ in range(20):
        assert styles.select_file_wildcard_choice("forest|{morning|evening}") in {
            "forest",
            "morning",
            "evening",
        }

    assert (
        styles.select_file_wildcard_choice("{morning:1|evening:0}", seed=1)
        == "morning"
    )
    print("file wildcard selection tests passed")


if __name__ == "__main__":
    main()

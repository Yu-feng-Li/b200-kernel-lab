"""Check the source dependency graph without importing GPU or Modal modules."""
import ast
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
import re
import unittest

from lab import ROOT


LAYERS = {
    "lab": 0, "kernels": 1, "baselines": 2, "integration": 3,
    "modal_runner": 4, "local_analysis": 4, "dashboard": 4, "scripts": 4, "run": 4,
}
ALLOWED = {
    "lab": {"lab"},
    "kernels": {"lab", "kernels"},
    "baselines": {"lab", "baselines"},
    "integration": {"lab", "kernels", "integration"},
}
CLIENT = {"lab", "local_analysis", "dashboard", "scripts", "run"}
GPU = {"torch", "cuda", "cutlass", "triton", "cupy", "nvidia", "flashinfer", "flash_attn", "cudnn"}


def imports(tree, *, module_scope=False):
    """Follow conditionals and try blocks, including optional imports."""
    if isinstance(tree, (ast.Import, ast.ImportFrom)):
        yield tree
    elif not (module_scope and isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))):
        for child in ast.iter_child_nodes(tree):
            yield from imports(child, module_scope=module_scope)


class ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = {}
        for root in LAYERS:
            paths = (ROOT / root).rglob("*.py") if root != "run" else [ROOT / "run.py"]
            for path in paths:
                module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
                cls.paths[module.removesuffix(".__init__")] = path
        cls.trees = {m: ast.parse(p.read_text(), filename=str(p)) for m, p in cls.paths.items()}

    def targets(self, module, node):
        if isinstance(node, ast.Import):
            return [a.name for a in node.names]
        base = node.module or ""
        if node.level:
            package = module if self.paths[module].name == "__init__.py" else module.rpartition(".")[0]
            base = resolve_name("." * node.level + base, package)
        return [f"{base}.{a.name}" if f"{base}.{a.name}" in self.paths else base for a in node.names]

    def test_layer_and_module_dag(self):
        graph = {m: set() for m in self.paths}
        packages = {p: set() for p in LAYERS}
        for module, tree in self.trees.items():
            source = module.split(".")[0]
            for node in imports(tree):
                for target in self.targets(module, node):
                    root = target.split(".")[0]
                    if root not in LAYERS:
                        continue
                    message = f"{module}:{node.lineno} imports {target}"
                    self.assertIn(target, self.paths, message)
                    if source in ALLOWED and not (source == "baselines" and target == "kernels.common.inputs"):
                        self.assertIn(root, ALLOWED[source], message)
                    self.assertLessEqual(LAYERS[root], LAYERS[source], message)
                    if source in CLIENT and source != "run":
                        self.assertNotIn(root, {"kernels", "integration", "baselines", "modal_runner"}, message)
                    if source != root:
                        packages[source].add(root)
                    graph[module].add(target)
        try:
            tuple(TopologicalSorter(graph).static_order())
            tuple(TopologicalSorter(packages).static_order())
        except CycleError as exc:
            self.fail(f"Import cycle: {' -> '.join(exc.args[1])}")

    def test_client_imports_without_gpu(self):
        for module, tree in self.trees.items():
            root = module.split(".")[0]
            if root not in CLIENT:
                continue
            for node in imports(tree, module_scope=root == "run"):
                for target in self.targets(module, node):
                    self.assertNotIn(target.split(".")[0], GPU, f"{module}:{node.lineno} imports {target}")

    def test_production_kernels_have_no_historical_dependencies(self):
        historical = re.compile(r"(?:^|[._])(?:legacy|v\d+|sweep)(?:[._]|$)")
        for module, tree in self.trees.items():
            if not module.startswith("kernels.") or "legacy" in module.split("."):
                continue
            self.assertIsNone(historical.search(module), module)
            for node in imports(tree):
                for target in self.targets(module, node):
                    self.assertIsNone(historical.search(target), f"{module}:{node.lineno} imports {target}")

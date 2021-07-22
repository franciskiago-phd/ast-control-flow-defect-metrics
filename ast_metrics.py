import ast
import math
from dataclasses import dataclass


@dataclass
class FunctionMetrics:
    name: str
    loc: int
    cyclomatic: int
    max_nesting: int
    halstead_volume: float


class _FuncVisitor(ast.NodeVisitor):
    BRANCH_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)

    def __init__(self):
        self.cyclomatic = 1
        self.max_nesting = 0
        self._depth = 0
        self.operators = []
        self.operands = []

    def _enter_branch(self, node):
        self.cyclomatic += 1
        self._depth += 1
        if self._depth > self.max_nesting:
            self.max_nesting = self._depth
        self.operators.append(type(node).__name__)
        self.generic_visit(node)
        self._depth -= 1

    def visit_If(self, node): self._enter_branch(node)
    def visit_For(self, node): self._enter_branch(node)
    def visit_AsyncFor(self, node): self._enter_branch(node)
    def visit_While(self, node): self._enter_branch(node)
    def visit_Try(self, node): self._enter_branch(node)
    def visit_ExceptHandler(self, node): self._enter_branch(node)
    def visit_IfExp(self, node): self._enter_branch(node)

    def visit_BoolOp(self, node):
        self.cyclomatic += max(0, len(node.values) - 1)
        self.operators.append(type(node.op).__name__)
        self.generic_visit(node)

    def visit_BinOp(self, node):
        self.operators.append(type(node.op).__name__)
        self.generic_visit(node)

    def visit_Compare(self, node):
        for op in node.ops:
            self.operators.append(type(op).__name__)
        self.generic_visit(node)

    def visit_Name(self, node):
        self.operands.append(node.id)
        self.generic_visit(node)

    def visit_Constant(self, node):
        self.operands.append(repr(node.value))
        self.generic_visit(node)


def extract_function_metrics(source: str):
    tree = ast.parse(source)
    results = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            v = _FuncVisitor()
            for stmt in node.body:
                v.visit(stmt)
            N1, N2 = len(v.operators), len(v.operands)
            n1, n2 = len(set(v.operators)), len(set(v.operands))
            vocab = max(1, n1 + n2)
            vol = float((N1 + N2) * math.log2(vocab)) if (N1 + N2) > 0 else 0.0
            loc = (getattr(node, "end_lineno", node.lineno) - node.lineno) + 1
            results.append(FunctionMetrics(node.name, loc, v.cyclomatic, v.max_nesting, vol))
    return results

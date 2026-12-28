# SPDX-License-Identifier: Apache-2.0
"""Static UT routing checks, including modules skipped before collection."""

import ast
from pathlib import Path

# .github/workflows/ut.yaml excludes exactly the union in scripts/ci/ppu_pin_ut.sh.
PIN_MARKS = {"requires_runtime", "upstream_source", "ppu", "cap80", "cap89"}
_FUNCTION = ast.FunctionDef | ast.AsyncFunctionDef


def _argument(call, position, name):
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def has_runtime_importorskip(nodes) -> bool:
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            (isinstance(func, ast.Name) and func.id == "importorskip")
            or (isinstance(func, ast.Attribute) and func.attr == "importorskip")
        ):
            continue
        arg = _argument(node, 0, "modname")
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if arg.value.partition(".")[0] in {"torch", "vllm", "triton"}:
                return True
    return False


def _pin_mark(expr):
    if isinstance(expr, ast.List | ast.Tuple):
        return any(map(_pin_mark, expr.elts))
    if isinstance(expr, ast.Call):
        expr = expr.func
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr in PIN_MARKS
        and ast.unparse(expr.value) == "pytest.mark"
    )


def _routed(decorator):
    if _pin_mark(decorator):
        return True
    if not isinstance(decorator, ast.Call) or (
        ast.unparse(decorator.func) != "pytest.mark.parametrize"
    ):
        return False
    # One fully marked axis covers the entire Cartesian product. A single
    # marked case must not hide its unmarked siblings.
    values = _argument(decorator, 1, "argvalues")
    return (
        isinstance(values, ast.List | ast.Tuple)
        and bool(values.elts)
        and all(
            isinstance(case, ast.Call)
            and ast.unparse(case.func) == "pytest.param"
            and any(kw.arg == "marks" and _pin_mark(kw.value) for kw in case.keywords)
            for case in values.elts
        )
    )


def _scope_marked(scope):
    for stmt in reversed(scope.body):
        if isinstance(stmt, ast.Assign | ast.AnnAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
                return _pin_mark(stmt.value)
    return False


def _calls(node):
    # Building a stub class does not execute its methods.
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _FUNCTION | ast.ClassDef | ast.Lambda):
            continue
        if isinstance(child, ast.Call):
            yield child
        yield from _calls(child)


def _usefixtures(decorators):
    return {
        arg.value
        for d in decorators
        if isinstance(d, ast.Call) and ast.unparse(d.func) == "pytest.mark.usefixtures"
        for arg in d.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    }


def _runtime_functions(module, methods, class_fixtures):
    """Resolve calls and fixtures separately, using AST nodes as identities."""
    functions = [*module.values(), *methods.values()]
    fixtures = {}
    autouse = set()
    for func in functions:
        for decorator in func.decorator_list:
            call = isinstance(decorator, ast.Call)
            if ast.unparse(decorator.func if call else decorator) != "pytest.fixture":
                continue
            options = {
                kw.arg: kw.value.value
                for kw in (decorator.keywords if call else ())
                if isinstance(kw.value, ast.Constant)
            }
            name = options.get("name") or func.name
            if options.get("autouse") is True:
                autouse.add(name)
            fixtures[name] = func

    runtime = set()
    dependencies = {}
    for func in functions:
        calls = list(_calls(func))
        if has_runtime_importorskip(calls):
            runtime.add(func)
        refs = dependencies[func] = set()
        for node in calls:
            target = node.func
            if isinstance(target, ast.Name) and target.id in module:
                refs.add(module[target.id])
            elif (
                func in methods.values()
                and isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id in {"self", "cls"}
                and target.attr in methods
            ):
                refs.add(methods[target.attr])
        # Ordinary helper arguments are supplied by callers, not pytest.
        if func.name.startswith("test") or func in fixtures.values():
            names = {arg.arg for arg in func.args.args + func.args.kwonlyargs}
            if func.name.startswith("test"):
                names.update(autouse, class_fixtures, _usefixtures(func.decorator_list))
            refs.update(fixtures[name] for name in names if name in fixtures)
    while (
        added := {func for func, refs in dependencies.items() if refs & runtime}
        - runtime
    ):
        runtime.update(added)
    return runtime


def unrouted_tests(source: str) -> set[str]:
    if "importorskip" not in source:
        return set()
    tree = ast.parse(source)
    if _scope_marked(tree):
        return set()
    functions = {n.name: n for n in tree.body if isinstance(n, _FUNCTION)}
    module_skip = has_runtime_importorskip(_calls(tree))

    def check(tests, required, skip):
        return {
            f.name
            for f in tests.values()
            if f.name.startswith("test")
            and (skip or f in required)
            and not any(map(_routed, f.decorator_list))
        }

    missing = check(functions, _runtime_functions(functions, {}, set()), module_skip)
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or not cls.name.startswith("Test"):
            continue
        if _scope_marked(cls) or any(map(_routed, cls.decorator_list)):
            continue
        methods = {n.name: n for n in cls.body if isinstance(n, _FUNCTION)}
        required = _runtime_functions(
            functions, methods, _usefixtures(cls.decorator_list)
        )
        skip = module_skip or has_runtime_importorskip(_calls(cls))
        missing.update(f"{cls.name}::{name}" for name in check(methods, required, skip))
    return missing


def _test_modules(root: Path):
    return (
        path
        for path in root.rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    )


def unrouted_ut_tests(ut: Path) -> set[str]:
    return {
        f"{path.relative_to(ut).as_posix()}::{name}"
        for path in _test_modules(ut)
        for name in unrouted_tests(path.read_text(encoding="utf-8"))
    }


def orphaned_tests(tests: Path) -> list[str]:
    return sorted(
        path.relative_to(tests.parent).as_posix()
        for path in _test_modules(tests)
        if path.relative_to(tests).parts[0] not in {"ut", "e2e"}
    )

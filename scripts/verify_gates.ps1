$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

function Invoke-GateCommand {
    param(
        [Parameter(Mandatory = $true)][string]$GateName,
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    Write-Host "=== $GateName ===" -ForegroundColor Cyan
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$GateName failed with exit code $LASTEXITCODE."
    }
}

Push-Location $RepoRoot
try {
    $PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe'
    $RuffExe = Join-Path $RepoRoot '.venv\Scripts\ruff.exe'
    $MypyExe = Join-Path $RepoRoot '.venv\Scripts\mypy.exe'
    $PytestExe = Join-Path $RepoRoot '.venv\Scripts\pytest.exe'

    foreach ($tool in @($PythonExe, $RuffExe, $MypyExe, $PytestExe)) {
        if (-not (Test-Path $tool)) {
            throw "Required toolchain binary missing: $tool"
        }
    }

    Write-Host '=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===' -ForegroundColor Cyan
    $ExcludedDirs = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase
    )
    foreach ($dirName in @('.venv', '.git', '__pycache__', '.mypy_cache', '.ruff_cache', '.pytest_cache', 'data')) {
        [void]$ExcludedDirs.Add($dirName)
    }
    $TargetExts = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase
    )
    foreach ($ext in @('.py', '.md', '.ps1', '.toml', '.json', '.yml', '.yaml')) {
        [void]$TargetExts.Add($ext)
    }

    $Utf8Strict = [System.Text.UTF8Encoding]::new($false, $true)
    $EncodingViolations = [System.Collections.Generic.List[string]]::new()
    $DirStack = [System.Collections.Generic.Stack[System.IO.DirectoryInfo]]::new()
    $DirStack.Push([System.IO.DirectoryInfo]::new($RepoRoot))
    $RepoRootPrefix = $RepoRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    $CheckedFileCount = 0

    while ($DirStack.Count -gt 0) {
        $CurrentDir = $DirStack.Pop()
        foreach ($SubDir in $CurrentDir.GetDirectories()) {
            if ($ExcludedDirs.Contains($SubDir.Name) -or $SubDir.Name.EndsWith('.egg-info', [System.StringComparison]::OrdinalIgnoreCase)) {
                continue
            }
            $DirStack.Push($SubDir)
        }
        foreach ($FileInfo in $CurrentDir.GetFiles()) {
            if (-not $TargetExts.Contains($FileInfo.Extension)) {
                continue
            }
            $CheckedFileCount++
            $RelPath = $FileInfo.FullName.Substring($RepoRootPrefix.Length).Replace('\', '/')
            $Bytes = [System.IO.File]::ReadAllBytes($FileInfo.FullName)
            if ($Bytes.Length -ge 3 -and $Bytes[0] -eq 0xEF -and $Bytes[1] -eq 0xBB -and $Bytes[2] -eq 0xBF) {
                $EncodingViolations.Add("${RelPath}: UTF-8 BOM (0xEF 0xBB 0xBF) detected")
            }
            if ([System.Array]::IndexOf($Bytes, [byte]0x0D) -ge 0) {
                $EncodingViolations.Add("${RelPath}: CR (0x0D) detected; LF-only required")
            }
            try {
                [void]$Utf8Strict.GetString($Bytes)
            }
            catch {
                $EncodingViolations.Add("${RelPath}: Invalid UTF-8 byte sequence")
            }
        }
    }

    if ($EncodingViolations.Count -gt 0) {
        $EncodingViolations | ForEach-Object { Write-Error $_ -ErrorAction Continue }
        throw "Gate 1 failed with $($EncodingViolations.Count) encoding/line-ending violation(s)."
    }
    Write-Host "Gate 1 passed ($CheckedFileCount files checked)." -ForegroundColor Green

    Write-Host '=== Gate 2: Python AST hygiene & hexagonal boundary check ===' -ForegroundColor Cyan
    $HygieneScript = @'
import ast
import pathlib
import re
import sys

repo_root = pathlib.Path.cwd()
src_root = repo_root / "src"
pkg_root = src_root / "bocpd_kalman_ntz"
tests_root = repo_root / "tests"

if not pkg_root.is_dir():
    print("Missing package directory: src/bocpd_kalman_ntz", file=sys.stderr)
    sys.exit(1)
if not tests_root.is_dir():
    print("Missing tests directory: tests", file=sys.stderr)
    sys.exit(1)

py_files: list[tuple[str, pathlib.Path]] = []
for scope, root in (("src", src_root), ("tests", tests_root)):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        py_files.append((scope, path))

if not any(scope == "src" for scope, _ in py_files):
    print("No Python files found under src/", file=sys.stderr)
    sys.exit(1)
if not any(scope == "tests" for scope, _ in py_files):
    print("No Python files found under tests/", file=sys.stderr)
    sys.exit(1)

pytest_env_token = "PYTEST_CURRENT_" + "TEST"
marker_pattern = re.compile(r"\b(?:" + "TO" + "DO" + "|" + "FIX" + "ME" + r")\b")
not_impl_token = "NotImplemented" + "Error"
banned_tokens = (
    "fibo" + "nacci",
    "elli" + "ott",
    "take_" + "profit",
    "take" + "profit",
)

layer_forbidden_internal: dict[str, set[str]] = {
    "domain": {"math", "engine", "infra", "app"},
    "math": {"engine", "infra", "app"},
    "engine": {"infra", "app"},
    "infra": {"math", "engine", "app"},
}
layer_forbidden_external: dict[str, set[str]] = {
    "domain": {"numpy", "scipy", "httpx", "sqlite3"},
    "math": {"httpx", "sqlite3"},
    "engine": {"httpx", "sqlite3"},
    "infra": {"numpy", "scipy"},
}

violations: list[str] = []


def is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def expr_tail_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return expr_tail_name(node.value)
    return None


def is_protocol_class(cls: ast.ClassDef) -> bool:
    return any(expr_tail_name(base) == "Protocol" for base in cls.bases)


def is_stub_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, in_protocol: bool) -> bool:
    if in_protocol:
        return True
    for dec in fn.decorator_list:
        name = expr_tail_name(dec)
        if name in {"abstractmethod", "overload"}:
            return True
    return False


def collect_docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ) and node.body:
            first = node.body[0]
            if is_docstring_stmt(first):
                assert isinstance(first, ast.Expr)
                ids.add(id(first.value))
    return ids


def check_ast_hygiene(
    rel: str,
    node: ast.AST,
    in_protocol: bool,
    in_non_stub_fn: bool,
) -> None:
    if isinstance(node, ast.ClassDef):
        cls_is_protocol = is_protocol_class(node)
        for child in ast.iter_child_nodes(node):
            check_ast_hygiene(rel, child, cls_is_protocol, False)
        return

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        stub_fn = is_stub_function(node, in_protocol)
        for child in ast.iter_child_nodes(node):
            check_ast_hygiene(rel, child, in_protocol, not stub_fn)
        return

    if isinstance(node, ast.ExceptHandler):
        non_doc = [
            stmt
            for idx, stmt in enumerate(node.body)
            if not (idx == 0 and is_docstring_stmt(stmt))
        ]
        if not non_doc or all(
            isinstance(stmt, ast.Pass)
            or (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and stmt.value.value is Ellipsis
            )
            for stmt in non_doc
        ):
            violations.append(f"{rel}:{node.lineno}: Silent except handler (pass/...) is forbidden")

    if isinstance(node, ast.Pass) and in_non_stub_fn:
        violations.append(f"{rel}:{node.lineno}: Bare pass inside non-protocol/non-stub function")

    for child in ast.iter_child_nodes(node):
        check_ast_hygiene(rel, child, in_protocol, in_non_stub_fn)


def check_banned_src_nodes(rel: str, tree: ast.AST, docstring_ids: set[int]) -> None:
    def inspect_text(lineno: int, label: str, text: str) -> None:
        lowered = text.lower()
        for token in banned_tokens:
            if token in lowered:
                violations.append(
                    f"{rel}:{lineno}: Banned heuristic identifier/string '{token}' in {label}"
                )

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inspect_text(lineno, type(node).__name__, node.name)
        elif isinstance(node, ast.arg):
            inspect_text(lineno, "argument", node.arg)
        elif isinstance(node, ast.Name):
            inspect_text(lineno, "name", node.id)
        elif isinstance(node, ast.Attribute):
            inspect_text(lineno, "attribute", node.attr)
        elif isinstance(node, ast.alias):
            inspect_text(lineno, "import alias", node.name)
            if node.asname:
                inspect_text(lineno, "import asname", node.asname)
        elif isinstance(node, ast.ImportFrom) and node.module:
            inspect_text(lineno, "import module", node.module)
        elif isinstance(node, ast.keyword) and node.arg:
            inspect_text(lineno, "keyword arg", node.arg)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_ids
        ):
            inspect_text(lineno, "string literal", node.value)


def resolve_import_targets(
    pkg_parts: list[str], node: ast.Import | ast.ImportFrom
) -> list[list[str]]:
    targets: list[list[str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name.split("."))
        return targets

    if node.level > 0:
        ascend = node.level - 1
        if ascend > len(pkg_parts):
            return targets
        base = pkg_parts[: len(pkg_parts) - ascend]
        if node.module:
            base = base + node.module.split(".")
    else:
        base = node.module.split(".") if node.module else []

    if base:
        targets.append(base)
    for alias in node.names:
        if alias.name != "*":
            targets.append(base + alias.name.split("."))
    return targets


def check_hexagonal_imports(rel: str, path: pathlib.Path, tree: ast.AST) -> None:
    try:
        rel_pkg = path.relative_to(pkg_root)
    except ValueError:
        return
    parts = rel_pkg.parts
    if len(parts) < 2:
        return
    layer = parts[0]
    if layer not in layer_forbidden_internal:
        return

    pkg_parts = ["bocpd_kalman_ntz", *parts[:-1]]
    forbidden_int = layer_forbidden_internal[layer]
    forbidden_ext = layer_forbidden_external[layer]

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for target in resolve_import_targets(pkg_parts, node):
            if not target:
                continue
            if target[0] == "bocpd_kalman_ntz":
                if len(target) >= 2 and target[1] in forbidden_int:
                    violations.append(
                        f"{rel}:{node.lineno}: Layer '{layer}' cannot import "
                        f"'bocpd_kalman_ntz.{target[1]}'"
                    )
            elif target[0] in forbidden_ext:
                violations.append(
                    f"{rel}:{node.lineno}: Layer '{layer}' cannot import '{target[0]}'"
                )


for scope, path in py_files:
    rel = path.relative_to(repo_root).as_posix()
    text = path.read_text(encoding="utf-8")

    if pytest_env_token in text:
        violations.append(f"{rel}: Forbidden reference to {pytest_env_token}")
    if marker_pattern.search(text):
        violations.append(f"{rel}: Forbidden unfinished marker found")
    if not_impl_token in text:
        violations.append(f"{rel}: Forbidden {not_impl_token} found")

    tree = ast.parse(text, filename=rel)
    check_ast_hygiene(rel, tree, False, False)

    if scope == "src":
        docstring_ids = collect_docstring_ids(tree)
        check_banned_src_nodes(rel, tree, docstring_ids)
        check_hexagonal_imports(rel, path, tree)

if violations:
    for item in violations:
        print(item, file=sys.stderr)
    sys.exit(1)

print(f"Gate 2 passed ({len(py_files)} Python files scanned).")
'@
    $HygieneScript | & $PythonExe -
    if ($LASTEXITCODE -ne 0) {
        throw "Gate 2 failed with exit code $LASTEXITCODE."
    }

    Invoke-GateCommand -GateName 'Gate 3: ruff check .' -Executable $RuffExe -Arguments @('check', '.')
    Invoke-GateCommand -GateName 'Gate 4: mypy --strict src' -Executable $MypyExe -Arguments @('--strict', 'src')
    Invoke-GateCommand -GateName 'Gate 5: pytest -v' -Executable $PytestExe -Arguments @('-v')

    Write-Host 'ALL VERIFICATION GATES PASSED.' -ForegroundColor Green
}
finally {
    Pop-Location
}

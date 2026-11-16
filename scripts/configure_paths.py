"""Preview or update executable, library and input path strings."""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replacement(value: str, rscript: str, r_library: str | None, inputs: dict) -> str:
    normalized = value.replace("\\", "/").rstrip("/")
    if "/" in normalized and normalized.rsplit("/", 1)[-1].lower() in {"rscript", "rscript.exe"}:
        return rscript
    if r_library and normalized.endswith("/figure_pdf_library"):
        return r_library
    for suffix in sorted(inputs, key=len, reverse=True):
        key = suffix.replace("\\", "/").rstrip("/")
        if normalized == key or normalized.endswith("/" + key):
            return inputs[suffix]
    return value


def candidates(text: str, suffix: str) -> set[str]:
    if suffix == ".py":
        return {node.value for node in ast.walk(ast.parse(text))
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    if suffix == ".json":
        values = []

        def visit(value):
            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)
            elif isinstance(value, str):
                values.append(value)

        visit(json.loads(text))
        return set(values)
    return {match.group(2) for match in re.finditer(r'''(["'])([^"'\r\n]+)\1''', text)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", type=Path, required=True)
    parser.add_argument("--r-library", type=Path)
    parser.add_argument("--input-map", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    executable = args.rscript.expanduser().resolve(strict=True)
    if not executable.is_file():
        parser.error("--rscript must identify an executable file")
    library = args.r_library.expanduser().resolve(strict=True) if args.r_library else None
    if library is not None and not library.is_dir():
        parser.error("--r-library must identify a directory")
    inputs = json.loads(args.input_map.read_text(encoding="utf-8")) if args.input_map else {}
    if not isinstance(inputs, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                              for k, v in inputs.items()):
        parser.error("--input-map must contain a JSON object of string path mappings")
    files = sorted(ROOT.glob("run*.py")) + sorted((ROOT / "src").glob("*.py"))
    files += sorted((ROOT / "src").glob("*.R"))
    for directory in ("config", "BRCA/config", "CRC/config"):
        files += [path for path in sorted((ROOT / directory).glob("*.json"))
                  if not path.name.startswith("paths.")]
    changed = []
    for path in files:
        original = path.read_text(encoding="utf-8-sig")
        text = original
        updates = {}
        for value in candidates(original, path.suffix):
            updated = replacement(value, executable.as_posix(), library.as_posix() if library else None, inputs)
            if value != updated:
                updates[value] = updated
        for old in sorted(updates, key=len, reverse=True):
            if path.suffix == ".json":
                text = text.replace(json.dumps(old), json.dumps(updates[old]))
            else:
                text = text.replace(old, updates[old])
        if text == original:
            continue
        if path.suffix == ".py":
            ast.parse(text)
        elif path.suffix == ".json":
            json.loads(text)
        if args.write:
            path.write_text(text, encoding="utf-8", newline="\n")
        changed.append(path.relative_to(ROOT).as_posix())
        print(path.relative_to(ROOT).as_posix())
        for old, new in sorted(updates.items()):
            print(f"  {old} -> {new}")
    print(f"{len(changed)} files {'updated' if args.write else 'would change; add --write to apply'}.")


if __name__ == "__main__":
    main()

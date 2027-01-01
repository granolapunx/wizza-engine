"""Inventory native RTX dependencies and same-path lineage. Never infer authorship from a filename."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import os
from pathlib import Path
import re


SUFFIXES = {".h", ".cuh", ".hpp", ".cpp", ".inl", ".inc", ".cc", ".cu", ".c"}
DIRECTIVE = re.compile(r'(?m)^[ \t]*#\s*include\s*["<]([^">]+)')
FOREIGN = re.compile(
    r'\b(?:WIZZA_(?:GPU_METAL|USE_HIP|USE_SYCL|HIP\w*|ARM64\w*|SK_NEON\w*)|'
    r'__HIP\w*|__aarch64__|_M_ARM64|ROCM_KPACK_PATH|metal_stdlib|arm_neon|'
    r'hip(?:blas|Malloc|Memcpy|Free|Stream)\w*)\b', re.I)


def text(file):
    return file.read_text(encoding="utf-8-sig")


def normalized(source):
    # This is a heuristic for white space and comments, not a C++ parser.
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S))


def graph(root):
    source = {}
    for section in ("runtime/src", "runtime/include", "runtime/tests", "runtime/third_party",
                    "qwen4", "muse", "nemo"):
        for file in (root / section).rglob("*"):
            if file.suffix in SUFFIXES and file.is_file():
                source[file.relative_to(root).as_posix()] = text(file)
    edges, parents, groups = (defaultdict(set) for _ in range(3))
    for name, data in source.items():
        for dep in DIRECTIVE.findall(data):
            if dep == "wizza/core/geometry_selected.hpp":
                # CMake generates one header per shape; the static graph is the union.
                for shape in ("q4_lite", "flash_next"):
                    edges[name].add(f"runtime/include/wizza/core/geometries/{shape}.hpp")
            for base in (os.path.dirname(name), "runtime/include", "runtime/src", "runtime",
                         "runtime/third_party/ggml", "qwen4", ""):
                key = os.path.normpath(os.path.join(base, dep)).replace("\\", "/")
                if key in source:
                    edges[name].add(key)
                    break
    for name, refs in edges.items():
        for ref in refs:
            parents[ref].add(name)
    for scope, folder in (("native", ""), ("hc", "runtime/"), ("tests", None)):
        if folder is None:
            todo = [name for name in source if name.startswith("runtime/tests/")]
        else:
            cmake = text(root / folder / "CMakeLists.txt").split("# QA is opt-in")[0]
            todo = [folder + src for src in re.findall(r'[\w/]+\.(?:cpp|cu)\b', cmake)
                    if "tests/" not in src]
        while todo:
            name = todo.pop()
            if name in source and scope not in groups[name]:
                groups[name].add(scope)
                todo.extend(edges[name])
    return source, groups, parents


def compiled(work):
    result = defaultdict(set)
    for label in ("host", "q4_lite", "flash_next", "qa"):
        listing = work / (label + ".deps")
        if not listing.exists():
            continue
        target = None
        for row in text(listing).splitlines():
            if "#deps" in row:
                target = "tests" if label == "qa" or "_test.dir" in row else label
                if "(VALID)" not in row:
                    target = None
                elif ".dir/" in row:
                    tu = row.split(".dir/", 1)[1].split(": #deps", 1)[0]
                    tu = tu.removesuffix(".obj").removesuffix(".o")
                    if tu.startswith("src/"):
                        tu = "runtime/" + tu
                    result[tu].add(target)
                continue
            if not target or not row.strip():
                continue
            path = os.path.normpath(row.strip()).replace("\\", "/")
            if "/native-v2/" in path:
                result[path.split("/native-v2/")[-1]].add(target)
    return result


def compare(data, reference):
    if data is None:
        return "retired"
    if reference is None:
        return "no same path"
    if data == reference:
        return "same text"
    if normalized(data) == normalized(reference):
        return "same without comments/space"
    return "differs"


def join(values):
    return "|".join(sorted(values)) or "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path, help="Unmodified native-v2 tree")
    parser.add_argument("--reference", required=True, type=Path, help="Allbit engine tree")
    parser.add_argument("--work", required=True, type=Path, help="Directory with Ninja .deps reports")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not (args.reference / "include/wizza").is_dir():
        parser.error("Reference must contain include/wizza")
    old, old_groups, _ = graph(args.before)
    new, groups, parents = graph(Path(__file__).resolve().parents[1] / "native-v2")
    units = compiled(args.work)
    args.output.mkdir(parents=True, exist_ok=True)
    for label, prefix in (("header", "runtime/include/"), ("source", "runtime/src/")):
        rows = []
        for name in sorted(set(old) | set(new)):
            if not name.startswith(prefix):
                continue
            ref = args.reference / name[len("runtime/"):]
            baseline = text(ref) if ref.is_file() else None
            prev, current = old.get(name), new.get(name)
            if current is None:
                action = "retired"
            elif prev is None:
                action = "new"
            else:
                action = "updated" if current != prev else "retained"
            rows.append([name, compare(prev, baseline) if prev is not None else "new",
                         join(old_groups[name]), join(groups[name]), join(units[name]),
                         compare(current, baseline), action, len(parents[name]), join(parents[name]),
                         hashlib.sha256(current.encode()).hexdigest() if current is not None else ""])
        with (args.output / f"rtx-{label}-audit.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["path", "before_vs_backup", "before_possible", "current_possible",
                             "ninja_dependencies", "current_vs_backup", "action", "direct_parents",
                             "included_by", "sha256_lf_utf8"])
            writer.writerows(rows)
        for idx in (1, 4, 5, 6):
            print(label, idx, dict(Counter(row[idx] for row in rows)))
    issues = []
    for name, data in new.items():
        if not name.startswith(("runtime/include/", "runtime/src/")):
            continue
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", data, flags=re.S)
        if FOREIGN.search(code):
            issues.append(name)
    if issues:
        raise SystemExit("Foreign backend symbols found in " + ", ".join(issues))


if __name__ == "__main__":
    main()


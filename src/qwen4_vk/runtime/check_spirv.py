#!/usr/bin/env python3
"""Validate compiled SPIR-V with spirv-val and enforce Honeykrisp <= 32768 B static shared memory."""
import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path

OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_MATRIX = 24
OP_TYPE_ARRAY = 28
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_CONSTANT = 43
OP_SPEC_CONSTANT = 50
OP_VARIABLE = 59
OP_MEMBER_DECORATE = 72
OP_DECORATE = 71

SC_WORKGROUP = 4
SC_PUSH_CONSTANT = 9
DEC_ARRAY_STRIDE = 6
DEC_OFFSET = 35


def parse_spirv_budgets(path: Path) -> tuple[int, int]:
    """Return (workgroup_shared_bytes, push_constant_bytes)."""
    data = path.read_bytes()
    if len(data) < 20 or len(data) % 4 != 0:
        raise AssertionError(f"{path}: invalid SPIR-V byte length {len(data)}")
    words = struct.unpack(f"<{len(data) // 4}I", data)
    if words[0] != 0x07230203:
        raise AssertionError(f"{path}: bad SPIR-V magic 0x{words[0]:08x}")

    types: dict[int, tuple[int, ...]] = {}
    constants: dict[int, int] = {}
    array_strides: dict[int, int] = {}
    member_offsets: dict[tuple[int, int], int] = {}
    workgroup_vars: list[int] = []
    push_vars: list[int] = []

    i = 5
    while i < len(words):
        count, op = words[i] >> 16, words[i] & 0xFFFF
        if count == 0 or i + count > len(words):
            raise AssertionError(f"{path}: malformed SPIR-V instruction at word {i}")
        a = words[i + 1 : i + count]
        if op in (OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_VECTOR, OP_TYPE_MATRIX,
                  OP_TYPE_ARRAY, OP_TYPE_STRUCT, OP_TYPE_POINTER):
            types[a[0]] = (op, *a[1:])
        elif op in (OP_CONSTANT, OP_SPEC_CONSTANT) and len(a) >= 3:
            constants[a[1]] = a[2]
        elif op == OP_VARIABLE and len(a) >= 3:
            if a[2] == SC_WORKGROUP:
                workgroup_vars.append(a[0])
            elif a[2] == SC_PUSH_CONSTANT:
                push_vars.append(a[0])
        elif op == OP_DECORATE and len(a) >= 3 and a[1] == DEC_ARRAY_STRIDE:
            array_strides[a[0]] = a[2]
        elif op == OP_MEMBER_DECORATE and len(a) >= 4 and a[2] == DEC_OFFSET:
            member_offsets[(a[0], a[1])] = a[3]
        i += count

    def type_align(type_id: int) -> int:
        t = types[type_id]
        op = t[0]
        if op in (OP_TYPE_INT, OP_TYPE_FLOAT):
            return max(1, t[1] // 8)
        if op == OP_TYPE_VECTOR:
            elem_sz = type_size(t[1])
            n = 4 if t[2] == 3 else t[2]
            return elem_sz * n
        if op == OP_TYPE_MATRIX:
            return type_align(t[1])
        if op == OP_TYPE_ARRAY:
            return type_align(t[1])
        if op == OP_TYPE_STRUCT:
            return max((type_align(m) for m in t[1:]), default=1)
        if op == OP_TYPE_POINTER:
            return type_align(t[2])
        return 4

    def type_size(type_id: int) -> int:
        t = types[type_id]
        op = t[0]
        if op in (OP_TYPE_INT, OP_TYPE_FLOAT):
            return t[1] // 8
        if op == OP_TYPE_VECTOR:
            return type_size(t[1]) * t[2]
        if op == OP_TYPE_MATRIX:
            return type_size(t[1]) * t[2]
        if op == OP_TYPE_ARRAY:
            elem_sz = array_strides.get(type_id, type_size(t[1]))
            if t[2] not in constants:
                raise AssertionError(f"{path}: non-constant array length id={t[2]} in Workgroup/PushConstant")
            return elem_sz * constants[t[2]]
        if op == OP_TYPE_STRUCT:
            members = t[1:]
            if not members:
                return 0
            cur = 0
            max_end = 0
            for idx, m in enumerate(members):
                msz = type_size(m)
                if (type_id, idx) in member_offsets:
                    off = member_offsets[(type_id, idx)]
                else:
                    al = type_align(m)
                    off = (cur + al - 1) // al * al
                cur = off + msz
                if cur > max_end:
                    max_end = cur
            return max_end
        if op == OP_TYPE_POINTER:
            return type_size(t[2])
        raise AssertionError(f"{path}: unaccounted SPIR-V type {t}")

    smem_bytes = sum(type_size(tid) for tid in workgroup_vars)
    push_bytes = sum(type_size(tid) for tid in push_vars)
    return smem_bytes, push_bytes


def run_spirv_val(path: Path, target_env: str) -> None:
    val = shutil.which("spirv-val")
    if not val:
        raise RuntimeError("spirv-val not found in PATH (install spirv-tools)")
    res = subprocess.run([val, "--target-env", target_env, str(path)], capture_output=True, text=True)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"spirv-val failed on {path}:\n{msg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shader", type=Path)
    ap.add_argument("--max-smem", type=int, default=32768)
    ap.add_argument("--max-push", type=int, default=128)
    ap.add_argument("--target-env", default="vulkan1.3")
    ap.add_argument("--no-val", action="store_true")
    args = ap.parse_args()

    if not args.no_val:
        run_spirv_val(args.shader, args.target_env)

    smem, push = parse_spirv_budgets(args.shader)
    if smem > args.max_smem:
        print(f"FAIL {args.shader.name}: static shared memory {smem} B > {args.max_smem} B", file=sys.stderr)
        return 1
    if push > args.max_push:
        print(f"FAIL {args.shader.name}: push constant block {push} B > {args.max_push} B", file=sys.stderr)
        return 1
    print(f"spirv-check PASS {args.shader.name}: smem={smem}/{args.max_smem} B, push={push}/{args.max_push} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())

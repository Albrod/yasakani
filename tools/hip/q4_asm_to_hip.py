#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Give the PTX inline-asm statements of the Qwen4 engine (src/qwen4) an AMD HIP branch.

Each supported `asm volatile(...)` statement becomes
    #if defined(__HIP_PLATFORM_AMD__)
      <HIP equivalent>
    #else
      <the original statement>
    #endif
so CUDA builds see the original text.  A `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` guard whose body is an
mma.sync statement is widened with `|| defined(__HIP_PLATFORM_AMD__)` (its #else branch is a no-op).  Supported:
mma.sync m16n8k16 f16/bf16 -> f32, m16n8k32 s8 -> s32 and m16n8k8 tf32 (with cvt.rna.tf32) (yskn_hip helpers, src/hip/rdna4/rdna4_helpers.cuh),
ld.global.{cs,ca,cg,nc,L1::no_allocate...}, ld.acquire.gpu, st.global.cs, st.{release,relaxed}.gpu,
atom.{acq_rel,acquire,release,relaxed}.gpu.global.add, fence.acq_rel.gpu.
Statements under >= 900 / >= 1200 guards (PDL, FP4 tensor cores, cvt) are left alone: HIP takes their #else.
Run from the repository root; idempotent (statements that already have a HIP branch are skipped)."""
import io, re, sys

SCALAR = {"u32": "unsigned", "s32": "int", "f32": "float", "u16": "unsigned short", "u64": "unsigned long long", "b32": "unsigned"}

def match_paren(s, i):  # s[i] == "(" -> index of the matching ")"
    depth = 0; j = i; instr = False
    while j < len(s):
        c = s[j]
        if instr:
            if c == "\\": j += 1
            elif c == '"': instr = False
        elif c == '"': instr = True
        elif c == "(": depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0: return j
        j += 1
    raise ValueError("unbalanced")

def split_top(s, sep):
    out, depth, cur, instr, k = [], 0, "", False, 0
    while k < len(s):
        c = s[k]
        if instr:
            cur += c
            if c == "\\": cur += s[k + 1]; k += 1
            elif c == '"': instr = False
        elif c == '"': instr = True; cur += c
        elif c in "([{": depth += 1; cur += c
        elif c in ")]}": depth -= 1; cur += c
        elif c == sep and depth == 0:
            if sep == ":" and s[k:k + 2] == "::":   # "::" between two empty sections
                out.append(cur); cur = ""; out.append(""); k += 2; continue
            out.append(cur); cur = ""
        else: cur += c
        k += 1
    out.append(cur)
    return out

def operands(sec):
    res = []
    for item in split_top(sec, ","):
        item = item.strip()
        if not item: continue
        m = re.match(r'"([^"]*)"\s*\((.*)\)\s*$', item, re.S)
        if not m: raise ValueError("operand " + item)
        res.append(m.group(2).strip())
    return res

def hip_for(templ, outs, ins):
    t = " ".join(templ.split())
    m = re.match(r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.(bf16|f16)\.\1\.f32\b", t)
    if m:
        kind = "bf16" if m.group(1) == "bf16" else "f16"
        return ("{ float _c[4] = {%s}; const unsigned _a[4] = {%s}; yskn_hip::mma_%s(_c, _a, %s, %s); %s }"
                % (", ".join(outs), ", ".join(ins[:4]), kind, ins[4], ins[5],
                   " ".join("%s = _c[%d];" % (o, i) for i, o in enumerate(outs))))
    if re.match(r"mma\.sync\.aligned\.m16n8k32\.row\.col\.s32\.s8\.s8\.s32\b", t):
        return ("{ int _d[4] = {%s}; const unsigned _a[4] = {%s}; yskn_hip::mma_s8s8_wmma(_d, _a, %s, %s); %s }"
                % (", ".join(outs), ", ".join(ins[:4]), ins[4], ins[5],
                   " ".join("%s = _d[%d];" % (o, i) for i, o in enumerate(outs))))
    if re.match(r"mma\.sync\.aligned\.m16n8k8\.row\.col\.f32\.tf32\.tf32\.f32\b", t):
        return ("{ float _c[4] = {%s}; const unsigned _a[4] = {%s}; yskn_hip::mma_tf32(_c, _a, %s, %s); %s }"
                % (", ".join(outs), ", ".join(ins[:4]), ins[4], ins[5],
                   " ".join("%s = _c[%d];" % (o, i) for i, o in enumerate(outs))))
    if t.startswith("cvt.rna.tf32.f32"):
        return "%s = yskn_hip::f2tf32_rna(%s);" % (outs[0], ins[0])
    if t.startswith("fence.acq_rel.gpu"):
        return "__threadfence();"
    m = re.match(r"ld\.(acquire\.gpu\.)?global\.([A-Za-z0-9_:.]*?)\.?(v[24]\.)?(u32|s32|f32|u16|u64|b32)\s", t + " ")
    if m:
        acq, quals, vec, ty = m.group(1), m.group(2) or "", m.group(3), m.group(4)
        sc = SCALAR[ty]
        if acq: ld = "__hip_atomic_load(%s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)"
        elif "cg" in quals.split("."): ld = "__hip_atomic_load(%s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)"
        elif "cs" in quals.split(".") or "L1::no_allocate" in quals: ld = "__builtin_nontemporal_load(%s)"
        else: ld = "(*(%s))"
        addr = ins[0]
        if vec:
            return ("{ const %s* _q = reinterpret_cast<const %s*>(%s); %s }"
                    % (sc, sc, addr, " ".join("%s = %s;" % (o, ld % ("_q + %d" % i)) for i, o in enumerate(outs))))
        return "%s = %s;" % (outs[0], ld % ("reinterpret_cast<const %s*>(%s)" % (sc, addr)))
    m = re.match(r"atom\.(acq_rel|acquire|release|relaxed)\.gpu\.global\.add\.(u32|s32)\s+%0,\s*\[%1\],\s*([^;\s]+);?$", t)
    if m:
        order = {"acq_rel": "__ATOMIC_ACQ_REL", "acquire": "__ATOMIC_ACQUIRE",
                 "release": "__ATOMIC_RELEASE", "relaxed": "__ATOMIC_RELAXED"}[m.group(1)]
        sc = SCALAR[m.group(2)]
        val = ins[1] if m.group(3) == "%2" else m.group(3)
        return ("%s = __hip_atomic_fetch_add(reinterpret_cast<%s*>(%s), (%s)(%s), %s, __HIP_MEMORY_SCOPE_AGENT);"
                % (outs[0], sc, ins[0], sc, val, order))
    m = re.match(r"st\.(release\.gpu\.|relaxed\.gpu\.)?global\.(cs\.)?(u32|s32|f32)\s+\[%0\],\s*([^;\s]+);?$", t)
    if m:
        sc = SCALAR[m.group(3)]
        p = "reinterpret_cast<%s*>(%s)" % (sc, ins[0])
        v = m.group(4)
        v = ins[int(v[1:])] if v.startswith("%") else v
        if m.group(1) == "release.gpu.": return "__hip_atomic_store(%s, (%s)(%s), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);" % (p, sc, v)
        if m.group(1) == "relaxed.gpu.": return "__hip_atomic_store(%s, (%s)(%s), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);" % (p, sc, v)
        return "__builtin_nontemporal_store((%s)(%s), %s);" % (sc, v, p)
    return None

GUARD800 = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800"

def widen(s):
    """Widen each `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` whose own branch holds a HIP branch."""
    lines = s.split("\n")
    for i, l in enumerate(lines):
        if l.strip() != GUARD800: continue
        depth = 0
        for j in range(i + 1, len(lines)):
            st = lines[j].strip()
            if st.startswith("#if"):
                if depth == 0 and st.startswith("#if defined(__HIP_PLATFORM_AMD__)"):
                    lines[i] = l.replace(GUARD800, "#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || defined(__HIP_PLATFORM_AMD__)")
                    break
                depth += 1
            elif st.startswith("#endif"):
                if depth == 0: break
                depth -= 1
            elif st.startswith(("#else", "#elif")) and depth == 0: break
    return "\n".join(lines)


def patch(path):
    src = io.open(path, encoding="utf-8", newline="").read()
    crlf = "\r\n" in src
    s = src.replace("\r\n", "\n")
    out, pos, n_done, skipped = [], 0, 0, []
    for m in re.finditer(r"\basm\s*(volatile\s*)?\(", s):
        start = m.start()
        if start < pos: continue
        close = match_paren(s, m.end() - 1)
        end = s.index(";", close) + 1
        body = s[m.end():close]
        parts = split_top(body, ":")
        templ = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', parts[0]))
        outs = operands(parts[1]) if len(parts) > 1 else []
        ins = operands(parts[2]) if len(parts) > 2 else []
        line_start = s.rfind("\n", 0, start) + 1
        prev = s[:line_start].rstrip("\n").split("\n")
        # guards: the nearest preprocessor line above
        guard = next((l.strip() for l in reversed(prev[-12:]) if l.strip().startswith("#")), "")
        if guard.startswith(("#if defined(__HIP_PLATFORM_AMD__)", "#else", "#elif")):
            continue   # already patched / inside an #else
        if ">= 900" in guard or ">= 1200" in guard or ">= 890" in guard:
            continue
        hip = hip_for(templ, outs, ins)
        if hip is None:
            skipped.append((s.count("\n", 0, start) + 1, " ".join(templ.split())[:60]))
            continue
        indent = s[line_start:start]
        out.append(s[pos:line_start])
        out.append("#if defined(__HIP_PLATFORM_AMD__)\n%s%s\n#else\n%s\n#endif\n" % (indent, hip, s[line_start:end]))
        pos = end + 1 if s[end:end + 1] == "\n" else end
        n_done += 1
    out.append(s[pos:])
    s2 = "".join(out)
    # widen the >= 800 guards whose body now has a HIP branch (mma wrappers)
    s2 = widen(s2)
    if s2 != s:
        io.open(path, "w", encoding="utf-8", newline="").write(s2.replace("\n", "\r\n") if crlf else s2)
    return n_done, skipped

if __name__ == "__main__":
    for p in sys.argv[1:]:
        n, sk = patch(p)
        print("%-34s %3d patched%s" % (p, n, "".join("\n    left: line %d %s" % x for x in sk)))

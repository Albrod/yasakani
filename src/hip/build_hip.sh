#!/usr/bin/env bash
set -euo pipefail
OUT=/mnt/d/work_12gb/v100_tp2/build_amd_hip
SRC=/mnt/d/work_12gb/v100_tp2/wt_q35/src/hip/yskn_rdna_lib.hip
mkdir -p "$OUT"

echo "=== 1. Building Dual-Arch Fatbinary libyskn_rdna_hip.so (gfx1100 RDNA3 + gfx1201 RDNA4) ==="
/opt/rocm/bin/hipcc -O3 -std=c++17 -shared -fPIC \
  --offload-arch=gfx1100 --offload-arch=gfx1201 \
  -Rpass-analysis=kernel-resource-usage \
  "$SRC" -o "$OUT/libyskn_rdna_hip.so" 2>&1 | tee "$OUT/hip_resource_usage.log"
ls -lh "$OUT/libyskn_rdna_hip.so"

echo ""
echo "=== 2. Emitting Real AMDGCN ISA Assembly for gfx1100 (RX 7900 XTX) & gfx1201 (RX 9070 XT) ==="
/opt/rocm/bin/hipcc -O3 -std=c++17 -S --cuda-device-only --offload-arch=gfx1100 "$SRC" -o "$OUT/yskn_gfx1100.s"
/opt/rocm/bin/hipcc -O3 -std=c++17 -S --cuda-device-only --offload-arch=gfx1201 "$SRC" -o "$OUT/yskn_gfx1201.s"

for ARCH in gfx1100 gfx1201; do
  S="$OUT/yskn_${ARCH}.s"
  echo "--- ISA AUDIT: $ARCH ---"
  echo -n "  v_wmma_f32_16x16x16_f16 (Matrix Core): "; grep -c 'v_wmma_f32_16x16x16_f16' "$S" || true
  echo -n "  v_dot4_i32_iu8 / i8 (INT8 dot4):       "; grep -cE 'v_dot4_i32_(iu8|i8)' "$S" || true
  echo -n "  v_pk_mul_f16 / fma_f16 (FP16x2):       "; grep -cE 'v_pk_(mul|fma)_f16' "$S" || true
  echo -n "  ds_bpermute_b32 (Wave32 shuffle):      "; grep -c 'ds_bpermute_b32' "$S" || true
  echo -n "  global_atomic_add_u64 (exact int64):   "; grep -c 'global_atomic_add_u64' "$S" || true
done

echo ""
echo "=== 3. Per-Kernel VGPR / SGPR / LDS / Scratch Spill Audit (gfx1100 & gfx1201) ==="
python3 - <<'PY'
import re
for arch in ("gfx1100", "gfx1201"):
    path = f"/mnt/d/work_12gb/v100_tp2/build_amd_hip/yskn_{arch}.s"
    txt = open(path).read()
    # Parse AMDHSA YAML metadata block
    m = re.search(r"amdhsa\.kernels:(.*?)amdhsa\.target:", txt, re.S)
    if not m:
        print(f"{arch}: metadata not found")
        continue
    entries = re.split(r"\n\s*-\s+\.args:", m.group(1))[1:]
    max_lds = 0
    max_vgpr = 0
    spills = []
    rows = []
    for e in entries:
        nm = re.search(r"\.name:\s+(\S+)", e)
        vg = re.search(r"\.vgpr_count:\s+(\d+)", e)
        sg = re.search(r"\.sgpr_count:\s+(\d+)", e)
        ld = re.search(r"\.group_segment_fixed_size:\s+(\d+)", e)
        sc = re.search(r"\.private_segment_fixed_size:\s+(\d+)", e)
        wf = re.search(r"\.wavefront_size:\s+(\d+)", e)
        if not nm: continue
        name = nm.group(1)
        v = int(vg.group(1)) if vg else 0
        s = int(sg.group(1)) if sg else 0
        l = int(ld.group(1)) if ld else 0
        p = int(sc.group(1)) if sc else 0
        w = int(wf.group(1)) if wf else 32
        max_lds = max(max_lds, l)
        max_vgpr = max(max_vgpr, v)
        if p > 0: spills.append((name, p))
        rows.append((name, w, v, s, l, p))
    print(f"\n[{arch}] Total kernels={len(rows)}, Wave={rows[0][1] if rows else '?'}, max_VGPR={max_vgpr}, max_static_LDS={max_lds} B (<=65536), kernels_with_scratch={len(spills)}")
    for name, w, v, s, l, p in rows:
        short = name.replace("_ZN9yskn_rdna", "")[:72]
        if any(k in name for k in ("g6_", "rotg4_", "tp2_", "ink2_", "ILi8ELi1ELb1", "ILi8ELi8ELb1", "ILi8ELi16ELb1", "ILi8ELi32ELb1", "ILi10ELi32ELb1")) or p > 0:
            print(f"  W{w} VGPR={v:3d} SGPR={s:3d} LDS={l:6d} B scratch={p:4d} B | {short}")
PY
echo "=== AMD_HIP_RDNA_AUDIT_COMPLETE ==="

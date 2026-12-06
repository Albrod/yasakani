// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors




















namespace yskn {

struct WkConvArgs     { Q35ConvArgs a;     const uint8_t* wk; };
struct WkStateArgs    { Q35StateArgs a;    const uint8_t* wk; };
struct WkAttnPostArgs { Q35AttnPostArgs a; const uint8_t* wk; };


__global__ void __launch_bounds__(128) wk_conv_kernel(WkConvArgs W) {
  const Q35ConvArgs& A = W.a;
  __shared__ float s_red[4];
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int ab_dim = 2 * gv;
  const int slot = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kind = slot < gk ? 0 : (slot < 2 * gk ? 1 : 2);        
  const int head = kind == 0 ? slot : (kind == 1 ? slot - gk : slot - 2 * gk);
  const int c = (kind == 0 ? 0 : (kind == 1 ? gk * Q35_GD : 2 * gk * Q35_GD)) + head * Q35_GD + tid;
  const uint16_t cw0 = A.conv_w[c * 4], cw1 = A.conv_w[c * 4 + 1], cw2 = A.conv_w[c * 4 + 2], cw3 = A.conv_w[c * 4 + 3];
  const int dp = W.wk ? (int)W.wk[t] : t;                                  
  uint16_t hv[3] = {0, 0, 0};
  #pragma unroll
  for (int k = 0; k < 3; ++k) if (dp - 3 + k < 0) hv[k] = __ldcg(A.hist + (size_t)(dp + k) * conv + c);                
  uint16_t c_dt = 0, c_al = 0;
  if (kind == 2 && tid == 0) { c_dt = A.dt_bias[head]; c_al = A.A_log[head]; }
  pdl_wait(); pdl_trigger();
  const float w0 = bf2f(cw0), w1 = bf2f(cw1), w2 = bf2f(cw2), w3 = bf2f(cw3);
  auto xin = [&](int r) { return r >= 0 ? bf2f(A.mixed[(size_t)r * conv + c]) : bf2f(hv[r - dp + 3]); };
  const bool wbdt_c = (W.wk && W.wk[48] == 2);
  const int r3c = dp >= 1 ? (wbdt_c ? (int)W.wk[64 + t]  : dp - 1) : (dp - 1);
  const int r2c = dp >= 2 ? (wbdt_c ? (int)W.wk[64 + r3c] : dp - 2) : (dp - 2);
  const int r1c = dp >= 3 ? (wbdt_c ? (int)W.wk[64 + r2c] : dp - 3) : (dp - 3);
  const float s1 = xin(r1c), s2 = xin(r2c), s3 = xin(r3c), x = bf2f(A.mixed[(size_t)t * conv + c]);
  const float acc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w0, s1), __fmul_rn(w1, s2)), __fmul_rn(w2, s3)), __fmul_rn(w3, x));
  const float act = rbf(q35_silu(rbf(acc)));
  if (kind == 2) {
    A.v[((size_t)t * gv + head) * Q35_GD + tid] = act;
    if (tid == 0) {
      const float b = A.ab[(size_t)t * ab_dim + head], a = A.ab[(size_t)t * ab_dim + gv + head];
      A.beta[(size_t)t * gv + head] = rbf(q35_sigmoid(b));
      const float sp_in = __fadd_rn(a, bf2f(c_dt));
      const float sp = q35_softplus(sp_in);
      A.g[(size_t)t * gv + head] = __fmul_rn(-q35_exp(bf2f(c_al)), sp);
    }
  } else {
    float ss = __fmul_rn(act, act);
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    const float tot = __fadd_rn(__fadd_rn(__fadd_rn(s_red[0], s_red[1]), s_red[2]), s_red[3]);
    const float y = __fmul_rn(act, q35_rsqrt(__fadd_rn(tot, 1e-6f)));
    if (kind == 0) A.q[((size_t)t * gk + head) * Q35_GD + tid] = __fmul_rn(y, 0.08838834764831845f);
    else A.k[((size_t)t * gk + head) * Q35_GD + tid] = y;
  }
}
void launch_wk_conv(const Q35ConvArgs& A, const uint8_t* wk, cudaStream_t st) {
  if (wk && A.M > 16) throw std::runtime_error("launch_wk_conv: a row table needs M <= 16");
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  launch_k(wk_conv_kernel, dim3(2 * gk + gv, A.M), dim3(128), 0, st, WkConvArgs{A, wk}); }





__global__ void __launch_bounds__(128) wk_state_kernel(WkStateArgs W) {
  const Q35StateArgs& A = W.a;
  __shared__ float sk[2][Q35_GD], sq[2][Q35_GD], skv[2][4][32], so[2][4][32];
  __shared__ float s_fork[4][32][32];
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, j = blockIdx.y * 32 + lane, kh = h / (Q35_GV / Q35_GK);
  float* const Sp = A.S + (size_t)h * Q35_GD * Q35_GD;
  float s[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s[r] = __ldcg(Sp + (size_t)(warp * 32 + r) * Q35_GD + j);
  const bool tab = W.wk != nullptr;
  const bool wbdt = tab && (W.wk[48] == 2);
  unsigned long long sw0 = 0ull, sw1 = 0ull, ow0 = 0ull, ow1 = 0ull;
  if (tab) {
    const uint4 u = __ldcg(reinterpret_cast<const uint4*>(W.wk + 16));
    sw0 = (unsigned long long)u.x | ((unsigned long long)u.y << 32); sw1 = (unsigned long long)u.z | ((unsigned long long)u.w << 32);
    if (wbdt) {
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(W.wk + 80));
      ow0 = (unsigned long long)v.x | ((unsigned long long)v.y << 32); ow1 = (unsigned long long)v.z | ((unsigned long long)v.w << 32);
    }
  }
  auto step = [&](int i) { return tab ? (int)(((i < 8 ? sw0 : sw1) >> (8 * (i & 7))) & 0xffull) : i; };
  auto wop  = [&](int i) { return (int)(((i < 8 ? ow0 : ow1) >> (8 * (i & 7))) & 0xffull); };
  pdl_wait(); pdl_trigger();
  if (A.n_commit > 0) {
    const int gt = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + tid;
    if (gt < conv) { const int n = A.n_commit; uint16_t o[3], nw[3];
      #pragma unroll
      for (int k = 0; k < 3; ++k) o[k] = A.hist[(size_t)k * conv + gt];
      #pragma unroll
      for (int k = 0; k < 3; ++k) { const int r = n - 3 + k; nw[k] = r >= 0 ? A.mixed[(size_t)r * conv + gt] : o[3 + r]; }
      #pragma unroll
      for (int k = 0; k < 3; ++k) A.hist[(size_t)k * conv + gt] = nw[k]; }
  }
  auto ld = [&](int t, float& k, float& q, float& g, float& b, float& v) {
    k = A.k[((size_t)t * gk + kh) * Q35_GD + tid]; q = A.q[((size_t)t * gk + kh) * Q35_GD + tid];
    g = A.g[(size_t)t * gv + h]; b = A.beta[(size_t)t * gv + h]; v = A.v[((size_t)t * gv + h) * Q35_GD + j]; };
  float nk = 0.f, nq = 0.f, ng = 0.f, nb = 0.f, nv = 0.f;
  int e = A.M > 0 ? step(0) : 0, prow = 0;
  if (A.M > 0) ld(e & 0x7f, nk, nq, ng, nb, nv);
  for (int i = 0; i < A.M; ++i) {
    const int pb = i & 1, row = e & 0x7f;
    const int op = wbdt ? wop(i) : ((e & 0x80) ? 4 : 0);
    const bool pop_f  = (op & 1) != 0;
    const bool leaf   = (op & 4) != 0;
    const bool push_f = (op & 16) != 0;
    if (pop_f) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) s[r] = s_fork[warp][r][lane];
    }
    sk[pb][tid] = nk; sq[pb][tid] = nq;
    const float eg = q35_exp(ng), bt = nb, vj = nv;
    const int en = i + 1 < A.M ? step(i + 1) : 0;
    if (i + 1 < A.M) ld(en & 0x7f, nk, nq, ng, nb, nv);
    __syncthreads();
    if (i > 0 && warp == 0) { const int qb = pb ^ 1;
      A.core[((size_t)prow * gv + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(so[qb][0][lane], so[qb][1][lane]), so[qb][2][lane]), so[qb][3][lane])); }
    float kv = 0.f;
    if (!leaf) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) { s[r] = __fmul_rn(s[r], eg); kv = __fadd_rn(kv, __fmul_rn(s[r], sk[pb][warp * 32 + r])); }
    } else {
      #pragma unroll
      for (int r = 0; r < 32; ++r) { const float sr = __fmul_rn(s[r], eg); kv = __fadd_rn(kv, __fmul_rn(sr, sk[pb][warp * 32 + r])); }
    }
    skv[pb][warp][lane] = kv;
    __syncthreads();
    const float d = __fmul_rn(__fsub_rn(vj, __fadd_rn(__fadd_rn(__fadd_rn(skv[pb][0][lane], skv[pb][1][lane]), skv[pb][2][lane]), skv[pb][3][lane])), bt);
    float o = 0.f;
    if (!leaf) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) { s[r] = __fadd_rn(s[r], __fmul_rn(sk[pb][warp * 32 + r], d)); o = __fadd_rn(o, __fmul_rn(s[r], sq[pb][warp * 32 + r])); }
      if (push_f) {
        #pragma unroll
        for (int r = 0; r < 32; ++r) s_fork[warp][r][lane] = s[r];
      }
    } else {
      #pragma unroll
      for (int r = 0; r < 32; ++r) { const float sr = __fadd_rn(__fmul_rn(s[r], eg), __fmul_rn(sk[pb][warp * 32 + r], d)); o = __fadd_rn(o, __fmul_rn(sr, sq[pb][warp * 32 + r])); }
    }
    so[pb][warp][lane] = o;
    if (!leaf && row + 1 == A.n_commit) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) Sp[(size_t)(warp * 32 + r) * Q35_GD + j] = s[r];
    }
    prow = row; e = en;
  }
  __syncthreads();
  if (A.M > 0 && warp == 0) { const int qb = (A.M - 1) & 1;
    A.core[((size_t)prow * gv + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(so[qb][0][lane], so[qb][1][lane]), so[qb][2][lane]), so[qb][3][lane])); }
}
void launch_wk_state(const Q35StateArgs& A, const uint8_t* wk, cudaStream_t st) {
  if (wk && (A.M > 16 || A.n_commit > 0)) throw std::runtime_error("launch_wk_state: a row table needs M <= 16 and a pass that does not commit");
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  launch_k(wk_state_kernel, dim3(gv, Q35_GD / 32), dim3(128), 0, st, WkStateArgs{A, wk}); }



__global__ void __launch_bounds__(512) wk_attn_post_kernel(WkAttnPostArgs W) {
  const Q35AttnPostArgs& A = W.a;
  __shared__ float buf[512], s_red[16];
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int kvb = kvh_n / 2;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* part; const float* tau; const int8_t* sg; int nw, N, n;
  if (blk < nh) { part = A.part_q; tau = A.tau_q; nw = A.nw_q; N = 2 * nh * Q35_HD; n = blk * 512 + tid; sg = A.sg_q + blk * 512; }
  else if (blk < nh + kvb) { part = A.part_k; tau = A.tau_k; nw = A.nw_k; N = kvh_n * Q35_HD; n = (blk - nh) * 512 + tid; sg = A.sg_k + (blk - nh) * 512; }
  else { part = A.part_v; tau = A.tau_v; nw = A.nw_v; N = kvh_n * Q35_HD; n = (blk - nh - kvb) * 512 + tid; sg = A.sg_v + (blk - nh - kvb) * 512; }
  const int d = tid & (Q35_HD - 1);
  const float c_tau = tau[n]; const int8_t c_sg = sg[tid]; const uint16_t c_nw = blk < nh + kvb ? (blk < nh ? A.qn_w : A.kn_w)[d] : 0;
  const int dp = W.wk ? (int)W.wk[tok] : tok;                              
  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blk + tok * gridDim.x, gridDim.x * gridDim.y);   
  const int base = *A.d_pos, pos = base + tok, rpos = base + dp;           
  long long acc = 0; float2 nrs = make_float2(0.f, 0.f);
  if (A.xsm.us) { acc = q35_xsm_ld(part, A.xsm.mode, nw, A.M, N, tok, n); if (A.xsm.mode != 3) nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok); }
  buf[tid] = A.xsm.us ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc), c_tau) : __fmul_rn(__fmul_rn(q35_xsm_fin(acc, A.xsm.mode, nrs.x), nrs.y), c_tau))
                      : __fmul_rn(c_tau, q35_combine(part, nw, A.M, N, tok, n)); __syncthreads();
  q35_inv_h512s(buf, (float)c_sg);
  const float* lptr = blk < nh ? A.lora_q : (blk < nh + kvb ? A.lora_k : A.lora_v);
  const float y = rbf(lptr ? __fadd_rn(buf[tid], lptr[(size_t)tok * N + n]) : buf[tid]);
  if (blk >= nh + kvb) {
    if (A.kvx.enabled && A.vp && A.vps_bf16) {
      const int kvh0 = (blk - nh - kvb) * 2;
      const size_t row0 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 1, pos, tok);
      const int stride = (A.kvx.flags & 4u) ? 96 : 128;
      __syncthreads();
      yskn_kvx::kvx_post_encode_store_v(y, kvh0, row0, row1, stride, A.kvx, buf, A.vp, A.vps_bf16, pos, rpos, tok);
    }
    return;
  }
  if (blk < nh && tid >= Q35_HD) A.gate16[((size_t)tok * nh + blk) * Q35_HD + d] = f2bf(y);
  float ss = __fmul_rn(y, y);
  for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  const int w0 = (tid >> 8) * 8; float tot = 0.f;
  for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w0 + w]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
  const float xn = rbf(__fmul_rn(__fmul_rn(y, r), __fadd_rn(1.f, bf2f(c_nw))));
  buf[tid] = xn;
  __syncthreads();
  float out = xn;
  if (d < Q35_RD / 2) { const float2 cs = A.rope[(size_t)rpos * (Q35_RD / 2) + d];                                        
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(-buf[tid + Q35_RD / 2], cs.y)))); }
  else if (d < Q35_RD) { const float2 cs = A.rope[(size_t)rpos * (Q35_RD / 2) + d - Q35_RD / 2];                          
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(buf[tid - Q35_RD / 2], cs.y)))); }
  if (A.kvx.enabled && A.kp && A.kps_bf16) {
    __syncthreads();
    if (blk < nh) {
      const int head = blk;
      const int kvh  = head / (Q35_NH / Q35_KVH);
      out = yskn_kvx::kvx_post_transform_q(out, head, kvh, d, A.kvx, buf);
      if (tid < Q35_HD) A.q16[((size_t)tok * nh + head) * Q35_HD + d] = f2bf(out);
    } else {
      const int kvh0 = (blk - nh) * 2;
      const size_t row0 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 1, pos, tok);
      const int stride = (A.kvx.flags & 4u) ? 96 : 128;
      yskn_kvx::kvx_post_encode_store_k(out, kvh0, row0, row1, stride, A.kvx, buf, A.kp, A.kps_bf16, pos, rpos, tok);
    }
  }
}
void launch_wk_attn_post(const Q35AttnPostArgs& A, const uint8_t* wk, cudaStream_t st) {
  if (wk && A.M > 16) throw std::runtime_error("launch_wk_attn_post: a row table needs M <= 16");
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int nb_tot = nh + kvh_n;
  launch_k(wk_attn_post_kernel, dim3(nb_tot, A.M), dim3(512), 0, st, WkAttnPostArgs{A, wk}); }

struct WkPromoteArgs2 { const WkCopy* tab; int src; int dst; int base; int max_ctx; int kvh_n; };
__global__ void __launch_bounds__(256) wk_promote2_kernel(WkPromoteArgs2 A) {
  pdl_wait(); pdl_trigger();
  const WkCopy c = A.tab[blockIdx.x]; const int tid = threadIdx.x, nt = blockDim.x;
  const int kvh_n = A.kvh_n > 0 ? A.kvh_n : Q35_KVH;
  if (c.kind == 0) {
    unsigned* const p = reinterpret_cast<unsigned*>(c.ptr); const int w = c.row_bytes / 4;
    for (int i = tid; i < w; i += nt) p[(size_t)A.dst * w + i] = p[(size_t)A.src * w + i];
  } else if (c.kind == 2) {                                               
    int8_t* const k8 = reinterpret_cast<int8_t*>(c.ptr);
    for (int i = tid; i < kvh_n * Q35_HD; i += nt) { const int kvh = i / Q35_HD, d = i % Q35_HD;
      k8[((size_t)kvh * A.max_ctx + A.base + A.dst) * Q35_HD + d] = k8[((size_t)kvh * A.max_ctx + A.base + A.src) * Q35_HD + d]; }
  } else if (c.kind == 3) {                                               
    float* const sc = reinterpret_cast<float*>(c.ptr);
    if (tid < kvh_n) sc[(size_t)tid * A.max_ctx + A.base + A.dst] = sc[(size_t)tid * A.max_ctx + A.base + A.src];
  } else if (c.kind == 4) {                                               
    unsigned* const p = reinterpret_cast<unsigned*>(c.ptr); const int w = c.row_bytes / 4;
    for (int i = tid; i < kvh_n * w; i += nt) { const int kvh = i / w, j = i - kvh * w;
      p[((size_t)kvh * A.max_ctx + A.base + A.dst) * w + j] = p[((size_t)kvh * A.max_ctx + A.base + A.src) * w + j]; }
  } else if (c.kind == 5) {
    const int sink_cap = c.row_bytes;
    const int sink_n = sink_cap - 16;
    if (sink_n > 0 && A.base + A.dst < sink_n && A.base + A.src < sink_cap) {
      uint16_t* const sk = reinterpret_cast<uint16_t*>(c.ptr);
      for (int i = tid; i < kvh_n * Q35_HD; i += nt) { const int kvh = i / Q35_HD, d = i % Q35_HD;
        sk[((size_t)kvh * sink_cap + A.base + A.dst) * Q35_HD + d] = sk[((size_t)kvh * sink_cap + A.base + A.src) * Q35_HD + d]; }
    }
  } else if (c.kind == 6) {
    const int ring_cap = c.row_bytes;
    const int sslot = (A.base + A.src) % ring_cap;
    const int dslot = (A.base + A.dst) % ring_cap;
    uint16_t* const sk = reinterpret_cast<uint16_t*>(c.ptr);
    for (int i = tid; i < kvh_n * Q35_HD; i += nt) { const int kvh = i / Q35_HD, d = i % Q35_HD;
      sk[((size_t)kvh * ring_cap + dslot) * Q35_HD + d] = sk[((size_t)kvh * ring_cap + sslot) * Q35_HD + d]; }
  } else {
    uint16_t* const kc = reinterpret_cast<uint16_t*>(c.ptr);
    for (int i = tid; i < kvh_n * Q35_HD; i += nt) { const int kvh = i / Q35_HD, d = i % Q35_HD;
      kc[((size_t)kvh * A.max_ctx + A.base + A.dst) * Q35_HD + d] = kc[((size_t)kvh * A.max_ctx + A.base + A.src) * Q35_HD + d]; }
  }
}
void launch_wk_promote(const WkCopy* tab, int n, int src, int dst, int base, int max_ctx, cudaStream_t st, int kvh_n) {
  if (src == dst || n <= 0) return;
  launch_k(wk_promote2_kernel, dim3(n), dim3(256), 0, st, WkPromoteArgs2{tab, src, dst, base, max_ctx, kvh_n}); }



__global__ void wk_fill_kernel(int* toks, const uint8_t* wk, const int* lg_idx, int k, int M) {
  pdl_wait(); pdl_trigger();
  const int t = threadIdx.x;
  if (t > k && t < M) { const int d = wk[t], rank = wk[32 + t]; toks[t] = lg_idx[(d - 1) * 8 + rank]; }
}
void launch_wk_fill(int* toks, const uint8_t* wk, const int* lg_idx, int k, int M, cudaStream_t st) {
  launch_k(wk_fill_kernel, dim3(1), dim3(32), 0, st, toks, wk, lg_idx, k, M); }

} 

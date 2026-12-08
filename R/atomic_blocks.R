# =====================================================================
# 共享 Transformer 原子组件: RMSNorm / RoPE / TransformerBlock
# 原仓库对应：stat-llm-lab/utils/atomic_blocks.R (含 FP32 RMSNorm 保护)
# =====================================================================

library(torch)

#' 均方根层归一化（带 FP32 溢出保护）
#'
#' 在 FP16 混合精度下，x^2 求和极易突破 65504 上界导致 Inf/NaN。
#' 因此内部强转为 float32 计算方差，最后还原为输入原始精度。
RMSNorm <- nn_module(
  "RMSNorm",
  initialize = function(dim, eps = 1e-6) {
    self$eps <- eps
    self$weight <- nn_parameter(torch_ones(dim))
  },
  forward = function(x) {
    # x: [B, S, D]
    orig_dtype <- x$dtype
    x_fp32 <- x$to(dtype = torch_float32())
    variance <- x_fp32$pow(2)$mean(dim = -1, keepdim = TRUE) # [B, S, 1]
    x_norm <- x_fp32 * torch_rsqrt(variance + self$eps)
    self$weight$to(dtype = orig_dtype) * x_norm$to(dtype = orig_dtype)
  }
)

#' 旋转位置编码（Rotary Position Embedding, NeoX/LLaMA 半分对风格）
#'
#' 注意 R torch 1-based 索引习惯：位置向量 t 从 1 起始。
RoPE <- nn_module(
  "RoPE",
  initialize = function(head_dim, max_seq_len = 1024, base = 10000) {
    if (head_dim %% 2 != 0) {
      stop("RoPE 要求 head_dim 必须为偶数。")
    }
    self$head_dim <- head_dim

    # 频率指数：theta_i = base^(-2i / d_h), i = 0, 1, ..., d_h/2 - 1
    inv_freq <- 1.0 / (base ^ (torch_arange(0, head_dim - 1, 2, dtype = torch_float32()) / head_dim))
    self$register_buffer("inv_freq", inv_freq)

    # 位置外积：freqs 形状 [max_seq_len, head_dim / 2]
    t <- torch_arange(1, max_seq_len, dtype = torch_float32())
    freqs <- torch_einsum("i,j->ij", list(t, self$inv_freq))
    emb <- torch_cat(list(freqs, freqs), dim = -1) # [max_seq_len, head_dim]

    # 预缓存为 [1, 1, max_seq_len, head_dim]，方便与 [B, H, S, head_dim] 广播
    self$register_buffer("cos_cached", emb$cos()$unsqueeze(1)$unsqueeze(1))
    self$register_buffer("sin_cached", emb$sin()$unsqueeze(1)$unsqueeze(1))
  },

  forward = function(q, k, offset = 0L) {
    # q, k: [B, H, S, head_dim]
    seq_len <- q$size(3)
    start_pos <- offset + 1L
    end_pos <- offset + seq_len

    cos <- self$cos_cached[, , start_pos:end_pos, ]$to(device = q$device, dtype = q$dtype)
    sin <- self$sin_cached[, , start_pos:end_pos, ]$to(device = q$device, dtype = q$dtype)

    rotate_half <- function(x) {
      d <- x$size(-1)
      x1 <- x$narrow(dim = -1, start = 1, length = d / 2)
      x2 <- x$narrow(dim = -1, start = d / 2 + 1, length = d / 2)
      torch_cat(list(-x2, x1), dim = -1)
    }

    q_embed <- (q * cos) + (rotate_half(q) * sin)
    k_embed <- (k * cos) + (rotate_half(k) * sin)
    list(q = q_embed, k = k_embed)
  }
)

#' Pre-Norm Transformer 原子块（MHA + RoPE + SwiGLU）
TransformerBlock <- nn_module(
  "TransformerBlock",
  initialize = function(dim, n_heads, max_seq_len = 1024) {
    if (dim %% n_heads != 0) {
      stop("dim 必须能被 n_heads 整除。")
    }
    self$norm1 <- RMSNorm(dim)
    self$n_heads <- n_heads
    self$head_dim <- dim %/% n_heads

    self$q_proj <- nn_linear(dim, dim, bias = FALSE)
    self$k_proj <- nn_linear(dim, dim, bias = FALSE)
    self$v_proj <- nn_linear(dim, dim, bias = FALSE)
    self$out_proj <- nn_linear(dim, dim, bias = FALSE)

    self$rope <- RoPE(self$head_dim, max_seq_len)

    self$norm2 <- RMSNorm(dim)
    # SwiGLU 标准隐层宽度：保持与传统 4*D 双线性 FFN 近似一致的参数量
    dim_hidden <- as.integer(dim * 8 / 3)
    self$w1 <- nn_linear(dim, dim_hidden, bias = FALSE)
    self$w2 <- nn_linear(dim, dim_hidden, bias = FALSE)
    self$w3 <- nn_linear(dim_hidden, dim, bias = FALSE)
  },

  forward = function(x) {
    # x: [B, S, D]
    B <- x$size(1)
    S <- x$size(2)
    D <- x$size(3)

    h_norm <- self$norm1(x) # [B, S, D]

    # 投影并重排为多头张量：[B, H, S, head_dim]
    q <- self$q_proj(h_norm)$view(c(B, S, self$n_heads, self$head_dim))$transpose(2, 3)$contiguous()
    k <- self$k_proj(h_norm)$view(c(B, S, self$n_heads, self$head_dim))$transpose(2, 3)$contiguous()
    v <- self$v_proj(h_norm)$view(c(B, S, self$n_heads, self$head_dim))$transpose(2, 3)$contiguous()

    rope_out <- self$rope(q, k)
    q <- rope_out$q
    k <- rope_out$k

    # CUDA/MPS 下转 FP16 以触发 FlashAttention / 高效 SDPA；CPU 保持原精度
    orig_dtype <- q$dtype
    use_fp16_sdpa <- (q$device$type != "cpu") && (orig_dtype == torch_float32())
    if (use_fp16_sdpa) {
      q <- q$to(dtype = torch_float16())
      k <- k$to(dtype = torch_float16())
      v <- v$to(dtype = torch_float16())
    }

    attn_out <- torch_scaled_dot_product_attention(
      query = q, key = k, value = v,
      attn_mask = NULL, is_causal = TRUE
    )
    attn_out <- attn_out$to(dtype = orig_dtype)$transpose(2, 3)$reshape(c(B, S, D))

    # 残差分支 1：自注意力
    x <- x + self$out_proj(attn_out)

    # 残差分支 2：SwiGLU 前馈网络
    h_norm2 <- self$norm2(x)
    gate <- nnf_silu(self$w1(h_norm2))
    ffn_out <- self$w3(gate * self$w2(h_norm2))

    x + ffn_out
  }
)

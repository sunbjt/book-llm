# =====================================================================
# 第 2 章可运行 Toy 脚本：原子组件前向、FP16 溢出保护与 RoPE 相对位置验证
# 运行方式：在 book-llm 根目录执行
#   Rscript scripts/toy_ch02_atomic_blocks.R
# =====================================================================

source("R/config.R")
source("R/atomic_blocks.R")
source("R/count_parameters.R")

torch_manual_seed(42)

env <- detect_lab_env()
cat(sprintf("当前运行模式: %s\n", env$mode))

# 1. 验证 TransformerBlock 在 Toy 与 Full 规格下的张量流与参数量
toy_hp <- get_lab_hparams("toy")
block_toy <- TransformerBlock(
  dim = toy_hp$dim,
  n_heads = toy_hp$n_heads,
  max_seq_len = toy_hp$seq_len
)$to(device = env$device)

x_toy <- torch_randn(toy_hp$batch_size, toy_hp$seq_len, toy_hp$dim, device = env$device)
with_no_grad({
  y_toy <- block_toy(x_toy)
})
cat(sprintf("Toy Block 输入形状: [%s] -> 输出形状: [%s]\n",
            paste(x_toy$shape, collapse = ", "),
            paste(y_toy$shape, collapse = ", ")))

# 2. 验证 FP16 下 RMSNorm 强转 FP32 的溢出保护效果
x_large <- torch_full(c(1, 4, 64), 300.0, dtype = torch_float16())
rms_unsafe_var <- x_large$pow(2)$mean(dim = -1, keepdim = TRUE)
rms_safe <- RMSNorm(64)$to(dtype = torch_float16())
with_no_grad({
  y_safe <- rms_safe(x_large)
})
cat(sprintf("FP16 直接平方均值（溢出为 Inf）: %s\n", as.numeric(rms_unsafe_var[1, 1, 1])))
cat(sprintf("FP32 保护后 RMSNorm 输出首位值:   %.4f (有限数: %s)\n",
            as.numeric(y_safe[1, 1, 1]), is.finite(as.numeric(y_safe[1, 1, 1]))))

# 3. 验证 RoPE 相对位置内积不变性: <RoPE(q, m), RoPE(k, n)> 只依赖于 m - n
rope <- RoPE(head_dim = 16, max_seq_len = 64)
q0 <- torch_randn(1, 1, 1, 16)
k0 <- torch_randn(1, 1, 1, 16)

# 构造同一向量在不同绝对位置 (m, n) 与 (m+5, n+5) 的内积
pair_dot <- function(pos_q, pos_k) {
  q_seq <- torch_zeros(1, 1, 32, 16)
  k_seq <- torch_zeros(1, 1, 32, 16)
  q_seq[, , pos_q, ] <- q0
  k_seq[, , pos_k, ] <- k0
  out <- rope(q_seq, k_seq)
  as.numeric((out$q[, , pos_q, ] * out$k[, , pos_k, ])$sum())
}

dot_2_5   <- pair_dot(2, 5)
dot_12_15 <- pair_dot(12, 15)
cat(sprintf("RoPE 内积 @(2,5) = %.6f vs @(12,15) = %.6f (差值 = %.2e)\n",
            dot_2_5, dot_12_15, abs(dot_2_5 - dot_12_15)))

# 4. 构建 Full 规格极简底座并统计参数量（验证 ~15.08M 基准）
full_hp <- get_lab_hparams("full")
FullBackbone <- nn_module(
  "FullBackbone",
  initialize = function(hp) {
    self$tok_emb <- nn_embedding(hp$vocab_size, hp$dim)
    self$layers <- nn_module_list(lapply(
      seq_len(hp$n_layers),
      function(i) TransformerBlock(hp$dim, hp$n_heads, hp$seq_len)
    ))
    self$norm_f <- RMSNorm(hp$dim)
  }
)
cat("\n--- Full 规格底座参数量（Weight Tying 共享输出头）---\n")
count_parameters(FullBackbone(full_hp))

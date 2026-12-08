# =====================================================================
# 第 6 章可运行 Toy 脚本：GQA 显存对比 + 梯度累加等价性 + KV Cache 加速验证
# 运行方式：
#   Rscript scripts/toy_ch06_decode_only_gqa.R
# =====================================================================

source("R/config.R")
source("R/count_parameters.R")
source("R/decode_only_gqa.R")

env <- detect_lab_env()
full_hp <- get_lab_hparams("full")

# 1. 对比 MHA (n_kv_heads = 8) 与 GQA (n_kv_heads = 2) 参数量及 KV Cache 显存
m_mha <- GQALM(full_hp$vocab_size, full_hp$dim, full_hp$n_layers,
                     full_hp$n_heads, full_hp$seq_len, n_kv_heads = 8L, multiple_of = 64L)
m_gqa <- GQALM(full_hp$vocab_size, full_hp$dim, full_hp$n_layers,
                     full_hp$n_heads, full_hp$seq_len, n_kv_heads = 2L, multiple_of = 64L)

p_mha <- count_parameters(m_mha, verbose = FALSE)$total_m
p_gqa <- count_parameters(m_gqa, verbose = FALSE)$total_m

# 计算推理时 (B=32, S=512, FP16=2 bytes) 的 KV Cache 占用 (MB)
calc_kv_mb <- function(B, S, L, n_kv_heads, head_dim, bytes = 2) {
  # 2 (K 和 V) * B * L * n_kv_heads * S * head_dim * bytes
  (2 * B * L * n_kv_heads * S * head_dim * bytes) / (1024^2)
}
kv_mha_mb <- calc_kv_mb(32, 512, full_hp$n_layers, 8L, full_hp$dim %/% full_hp$n_heads)
kv_gqa_mb <- calc_kv_mb(32, 512, full_hp$n_layers, 2L, full_hp$dim %/% full_hp$n_heads)

cat("=== Full 规格下 MHA vs GQA 资源对比 ===\n")
cat(sprintf("MHA (n_kv=8) 参数量: %.2f M | KV Cache (B=32, S=512, FP16): %.2f MB\n", p_mha, kv_mha_mb))
cat(sprintf("GQA (n_kv=2) 参数量: %.2f M | KV Cache (B=32, S=512, FP16): %.2f MB (压缩 %.1f 倍)\n",
            p_gqa, kv_gqa_mb, kv_mha_mb / kv_gqa_mb))

# 2. 验证梯度累加数学等价性：Batch=4 走 1 步 vs Batch=2 累加 2 步
torch_manual_seed(123)
m_full_b <- GQALM(256L, 64L, 2L, 4L, 64L, n_kv_heads = 2L, multiple_of = 32L)
m_accum  <- GQALM(256L, 64L, 2L, 4L, 64L, n_kv_heads = 2L, multiple_of = 32L)

# 拷贝完全相同的初始权重
invisible(with_no_grad({
  sd <- m_full_b$state_dict()
  m_accum$load_state_dict(sd)
}))

x_b <- torch_randint(1L, 256L, size = c(4L, 16L), dtype = torch_long())
y_b <- torch_randint(1L, 256L, size = c(4L, 16L), dtype = torch_long())

# 对照组 A：一次性喂入 Batch=4
opt_a <- optim_weight_decay_groups(m_full_b$parameters, lr = 1e-3, weight_decay = 0.05)
opt_a$zero_grad()
out_a <- m_full_b(list(x = x_b, y = y_b))
out_a$loss$backward()
opt_a$step()

# 实验组 B：拆成 2 个 Batch=2 微批次，梯度除以 2 后累加再 step
opt_b <- optim_weight_decay_groups(m_accum$parameters, lr = 1e-3, weight_decay = 0.05)
opt_b$zero_grad()
for (micro in list(1:2, 3:4)) {
  out_m <- m_accum(list(x = x_b[micro, ], y = y_b[micro, ]))
  (out_m$loss / 2.0)$backward()
}
opt_b$step()

max_param_diff <- max(vapply(names(m_full_b$parameters), function(nm) {
  as.numeric((m_full_b$parameters[[nm]] - m_accum$parameters[[nm]])$abs()$max())
}, numeric(1)))
cat(sprintf("\n梯度累加等价性验证 | 权重最大绝对偏差: %.2e\n", max_param_diff))

# 3. 验证 KV Cache 与无缓存全重算的数值一致性及速度对比
torch_manual_seed(42)
m_infer <- GQALM(256L, 64L, 4L, 8L, 256L, n_kv_heads = 2L, multiple_of = 32L)
prompt_ids <- sample(1:256L, 16L, replace = TRUE)

t0 <- proc.time()[["elapsed"]]
res_nocache <- generate_greedy_no_cache(m_infer, prompt_ids, max_new_tokens = 64L)
t_nocache <- proc.time()[["elapsed"]] - t0

t1 <- proc.time()[["elapsed"]]
res_cache <- generate_greedy_kv_cache(m_infer, prompt_ids, max_new_tokens = 64L)
t_cache <- proc.time()[["elapsed"]] - t1

max_logit_diff <- as.numeric((res_nocache$last_logits - res_cache$last_logits)$abs()$max())
ids_match <- identical(res_nocache$ids, res_cache$ids)

cat(sprintf("\nKV Cache 推理验证 (生成 64 tokens):\n"))
cat(sprintf("  生成序列完全一致: %s | 末步 Logits 最大偏差: %.2e\n", ids_match, max_logit_diff))
cat(sprintf("  无缓存耗时: %.3fs | 开启 KV Cache 耗时: %.3fs (加速 %.2fx)\n",
            t_nocache, t_cache, t_nocache / max(1e-6, t_cache)))

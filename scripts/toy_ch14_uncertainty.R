# =====================================================================
# 第 14 章可运行 Toy 脚本：Top-p vs 严格 Split Conformal + 语义熵 + 自验证
# 运行方式：
#   Rscript scripts/toy_ch14_uncertainty.R
# =====================================================================

source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/eval_benchmark.R")
source("R/uncertainty.R")

torch_manual_seed(42)
set.seed(42)

# 1. 准备分词器与 Toy Causal LM（划出前 18 样本训练，保留后 6 样本做校准+测试）
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch14_uncert_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_pretrain.bin")

writeLines(isolate_punct_spaces(texts), corpus_txt)
uniq_chars <- length(unique(unlist(strsplit(paste(texts, collapse = ""), ""))))
toy_vocab <- uniq_chars + 45L
tokenizer <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = toy_vocab)
invisible(pack_tokens_bin(tokenizer, texts, bin_file, block_target = 32L))
ds <- BinDataset(bin_file, seq_len = 32L)

n_all <- length(ds)
x_all <- torch_stack(lapply(seq_len(n_all), function(i) ds$.getitem(i)$x$x))
y_all <- torch_stack(lapply(seq_len(n_all), function(i) ds$.getitem(i)$y))

train_idx <- seq_len(n_all - 6L)
hold_idx  <- (n_all - 5L):n_all

model <- CausalLM(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 64L)
opt <- optim_adamw(model$parameters, lr = 4e-3, weight_decay = 0.01)
model$train()
for (ep in seq_len(48L)) {
  opt$zero_grad()
  out <- model(list(x = x_all[train_idx, ], y = y_all[train_idx, ]))
  out$loss$backward()
  nn_utils_clip_grad_norm_(model$parameters, max_norm = 1.0)
  opt$step()
}
model$eval()

# 2. 实验 A：在留出 Token 上对比启发式 Top-p (0.90) vs 严格 Split Conformal Prediction (alpha = 0.10)
with_no_grad({
  hold_logits <- model(list(x = x_all[hold_idx, ]))$logits # [6, 31, V]
  hold_probs  <- nnf_softmax(hold_logits, dim = -1L)$reshape(c(-1L, toy_vocab))
  hold_targets <- as.integer(as.array(y_all[hold_idx, ]$reshape(-1L)$to(device = "cpu")))
  hold_logits_2d <- hold_logits$reshape(c(-1L, toy_vocab))
})

# 将留出位置随机拆分为独立校准集（50%）与测试集（50%），保证可交换性
n_hold <- length(hold_targets)
perm <- sample.int(n_hold)
cal_pos  <- perm[seq_len(n_hold %/% 2L)]
test_pos <- perm[(n_hold %/% 2L + 1L):n_hold]

cp_cal <- split_conformal_calibrate(hold_probs[cal_pos, ], hold_targets[cal_pos], alpha = 0.10)
cat(sprintf(
  "=== 1. Split Conformal vs 启发式 Top-p (alpha=0.10, 目标覆盖率 90%%) ===\n校准分位数 q_hat = %.4f (cal_n = %d, 分位水平 = %.3f)\n",
  cp_cal$q_hat, cp_cal$n_cal, cp_cal$q_level
))

test_probs_mat <- as.matrix(hold_probs[test_pos, ]$to(device = "cpu"))
topp_cov <- logical(length(test_pos)); topp_size <- integer(length(test_pos))
cp_cov   <- logical(length(test_pos)); cp_size   <- integer(length(test_pos))

for (k in seq_along(test_pos)) {
  idx <- test_pos[k]
  y_true <- hold_targets[idx]
  tp <- sample_top_p_uncertainty(hold_logits_2d[idx, ], alpha = 0.10)
  topp_cov[k]  <- y_true %in% tp$candidate_set
  topp_size[k] <- tp$set_size

  cp_set <- predict_conformal_set(test_probs_mat[k, ], cp_cal$q_hat)
  cp_cov[k]  <- y_true %in% cp_set
  cp_size[k] <- length(cp_set)
}

cat(sprintf(
  "启发式 Top-p (0.90)     -> 实测覆盖率: %.1f%% | 平均集合大小: %.1f 词 (词表占比 %.1f%%)\n",
  mean(topp_cov) * 100, mean(topp_size), mean(topp_size) / toy_vocab * 100
))
cat(sprintf(
  "严格 Split Conformal    -> 实测覆盖率: %.1f%% | 平均集合大小: %.1f 词 (词表占比 %.1f%%)\n",
  mean(cp_cov) * 100, mean(cp_size), mean(cp_size) / toy_vocab * 100
))

# 3. 实验 B：不同温度下 语义熵 (Semantic Entropy) 与域内/域外提示对比
prompts_test <- list(
  in_domain  = "贝叶斯定理用于计算后验",
  out_domain = "火星探测器昨天发现"
)
temps <- c(0.2, 0.7, 1.2)
se_rows <- list()

cat("\n=== 2. 语义熵 (N=10 次蒙特卡洛采样) 温度与域外敏感度 ===\n")
for (dom in names(prompts_test)) {
  pr <- prompts_test[[dom]]
  for (tt in temps) {
    resps <- replicate(10L, generate_sample_text(model, tokenizer, pr, max_new_tokens = 12L, temperature = tt))
    se <- compute_semantic_entropy(resps)
    se_rows[[length(se_rows) + 1L]] <- data.frame(
      domain = dom, temperature = tt, n_clusters = se$n_clusters,
      semantic_entropy = round(se$entropy, 4),
      top_sample = substr(se$clusters[[1]][1], 1L, 18L)
    )
  }
}
se_df <- do.call(rbind, se_rows)
print(se_df)

# 4. 实验 C：外挂自验证器 (Best-of-4 对数似然重排与阈值拒答)
cat("\n=== 3. 外挂自验证器 (Self-Verifier) 重排与风控拒答 ===\n")
for (dom in names(prompts_test)) {
  pr <- prompts_test[[dom]]
  cands <- replicate(4L, generate_sample_text(model, tokenizer, pr, max_new_tokens = 10L, temperature = 1.1))
  cands <- cands[nzchar(trimws(cands))]
  if (length(cands) == 0L) cands <- c("概率", "机器")
  vr <- verify_candidates_rerank(model, tokenizer, pr, cands, reject_threshold = -4.0)
  cat(sprintf(
    "[%s] 最佳归一化似然: %.4f | 是否触发拒答 (< -4.0): %s | 最优续写: %s\n",
    dom, vr$best_score, ifelse(vr$rejected, "YES (拦截)", "NO (放行)"), vr$best_candidate
  ))
}

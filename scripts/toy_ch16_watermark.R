# =====================================================================
# 第 16 章可运行 Toy 脚本：绿名单水印注入、质量权衡与二项检测功效模拟
# 运行方式：
#   Rscript scripts/toy_ch16_watermark.R
# =====================================================================

source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/lrp_model.R")
source("R/watermark.R")

torch_manual_seed(42)
set.seed(42)

# 1. 原仓库实测统计量复算校验 (110 Token 命中 92 次)
n_lab <- 110L; hits_lab <- 92L; gamma_lab <- 0.5
z_lab <- (hits_lab - n_lab * gamma_lab) / sqrt(n_lab * gamma_lab * (1 - gamma_lab))
p_lab <- stats::pnorm(z_lab, lower.tail = FALSE)
cat(sprintf(
  "=== 1. 原仓库实测复算校验 ===\nN=%d, 命中=%d (%.2f%%) -> Z=%.4f, p=%.6e\n",
  n_lab, hits_lab, hits_lab / n_lab * 100, z_lab, p_lab
))

# 2. 训练 2 层 Toy LRP 模型用于实测不同 delta 水印强度下的质量-检出率权衡
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch16_wm_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_pretrain.bin")

writeLines(isolate_punct_spaces(texts), corpus_txt)
uniq_chars <- length(unique(unlist(strsplit(paste(texts, collapse = ""), ""))))
toy_vocab <- uniq_chars + 45L
tokenizer <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = toy_vocab)
# 故意在拼装时跳过 EOS 或以较长序列测试稳健生成
invisible(pack_tokens_bin(tokenizer, texts, bin_file, block_target = 32L))
ds <- BinDataset(bin_file, seq_len = 32L)

model <- LRPModel(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 64L)
x_all <- torch_stack(lapply(seq_len(length(ds)), function(i) ds$.getitem(i)$x$x))
y_all <- torch_stack(lapply(seq_len(length(ds)), function(i) ds$.getitem(i)$y))

opt <- optim_adamw(model$parameters, lr = 4e-3, weight_decay = 0.01)
model$train()
for (ep in seq_len(35L)) {
  opt$zero_grad()
  out <- model(list(x = x_all, y = y_all))
  out$loss$backward()
  nn_utils_clip_grad_norm_(model$parameters, max_norm = 1.0)
  opt$step()
}
model$eval()

deltas <- c(0.0, 1.0, 2.0, 4.0, 8.0)
prompts_wm <- c("贝叶斯定理用于计算", "梯度下降算法沿", "混合专家模型由")

cat("\n=== 2. 水印强度 delta 扫参（3 条提示词各生成 36 Token） ===\n")
delta_rows <- list()
for (dd in deltas) {
  hits_sum <- 0L; tok_sum <- 0L; lps <- numeric(0)
  for (pr in prompts_wm) {
    torch_manual_seed(100L + round(dd * 10L))
    res <- generate_with_watermark(
      model, tokenizer, pr,
      max_new_tokens = 36L, temperature = 0.7, top_k = 10L, rep_penalty = 1.2,
      use_watermark = (dd > 0), watermark_delta = dd, watermark_key = 421337L
    )
    vr <- verify_watermark(res$prompt_ids, res$gen_ids, toy_vocab, watermark_key = 421337L)
    hits_sum <- hits_sum + vr$green_hits
    tok_sum  <- tok_sum + vr$n_tokens
    lps <- c(lps, res$mean_logprob)
  }
  exp_h <- tok_sum * 0.5
  sd_h  <- sqrt(tok_sum * 0.25)
  z_val <- (hits_sum - exp_h) / sd_h
  delta_rows[[length(delta_rows) + 1L]] <- data.frame(
    delta       = dd,
    n_tokens    = tok_sum,
    green_hits  = hits_sum,
    hit_pct     = round(hits_sum / tok_sum * 100, 1),
    z_score     = round(z_val, 3),
    p_value     = signif(stats::pnorm(z_val, lower.tail = FALSE), 3),
    mean_logp   = round(mean(lps, na.rm = TRUE), 3)
  )
}
print(do.call(rbind, delta_rows))

# 3. 文本长度 N 与改写删改攻击下的统计检验功效 (Power, alpha 对应 Z >= 2.0)
lengths <- c(15L, 30L, 60L, 110L, 160L)
attack_rates <- c(0.0, 0.20, 0.40) # 0% 原生水印, 20% 改写, 40% 重度改写
base_p_green <- 0.80

cat("\n=== 3. 不同长度与改写攻击率下的水印检出功效 (Z >= 2.0) ===\n")
pwr_rows <- list()
for (atk in attack_rates) {
  eff_p <- (1 - atk) * base_p_green + atk * 0.50
  for (N in lengths) {
    # Exact binomial tail: P(X >= ceil(0.5*N + 2.0*sqrt(0.25*N)))
    crit_k <- ceiling(N * 0.5 + 2.0 * sqrt(N * 0.25))
    power <- stats::pbinom(crit_k - 1L, size = N, prob = eff_p, lower.tail = FALSE)
    fpr   <- stats::pbinom(crit_k - 1L, size = N, prob = 0.50,  lower.tail = FALSE)
    pwr_rows[[length(pwr_rows) + 1L]] <- data.frame(
      attack_pct = sprintf("%d%% 改写", round(atk * 100)),
      eff_green  = eff_p,
      N          = N,
      power_pct  = round(power * 100, 1),
      human_fpr  = round(fpr * 100, 2)
    )
  }
}
print(do.call(rbind, pwr_rows))

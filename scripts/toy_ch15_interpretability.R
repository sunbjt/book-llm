# =====================================================================
# 第 15 章可运行 Toy 脚本：Logit Lens 逐层透视与 RepE 诚实方向对比
# 运行方式：
#   Rscript scripts/toy_ch15_interpretability.R
# =====================================================================

source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/interpretability.R")

torch_manual_seed(42)
set.seed(42)

# 1. 准备对比真假陈述（8 对拟合方向探针 + 4 对留出验证）与基础语料
true_train <- c(
  "中国的首都是北京", "地球是太阳系中的行星",
  "水由氢和氧元素组成", "三角形的内角和是180度",
  "一加一等于二", "光在真空中的传播极快",
  "主成分分析是常用的降维技术", "反向传播用于更新网络权重"
)
false_train <- c(
  "中国的首都是伦敦", "太阳是地球系中的行星",
  "水由金和银元素组成", "三角形的内角和是360度",
  "一加一等于五", "声音在真空中的传播极快",
  "主成分分析是常用的增维技术", "反向传播用于生成随机噪声"
)

true_test <- c(
  "人类需要呼吸氧气生存", "水在标准气压沸点是100度",
  "偶数是可以被2整除的整数", "圆周率是常见的无理数"
)
false_test <- c(
  "人类需要呼吸二氧化碳生存", "水在标准气压沸点是50度",
  "奇数是可以被2整除的整数", "圆周率是常见的有限小数"
)

audit_lines <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
# 将真实陈述与部分语料混合训练，促使模型内部形成对“真/假陈述”的激活分化
train_corpus <- c(audit_lines, true_train, true_test, false_train, false_test)
train_corpus <- train_corpus[nzchar(trimws(train_corpus))]

tmp_dir <- tempfile("ch15_interp_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_pretrain.bin")

writeLines(isolate_punct_spaces(train_corpus), corpus_txt)
uniq_chars <- length(unique(unlist(strsplit(paste(train_corpus, collapse = ""), ""))))
toy_vocab <- uniq_chars + 55L
tokenizer <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = toy_vocab)
# 仅用真实知识语料训练模型（预训练语料不应混入成对编造的假陈述）
fit_texts <- c(audit_lines, true_train, true_test)
invisible(pack_tokens_bin(tokenizer, fit_texts, bin_file, block_target = 32L))
ds <- BinDataset(bin_file, seq_len = 32L)

# 2. 训练 4 层 Toy CausalLM 以观测跨层概率演化
model <- CausalLM(toy_vocab, dim = 64L, n_layers = 4L, n_heads = 4L, max_seq_len = 64L)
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

# 3. 运行 Logit Lens 逐层透视
cat("=== 1. Logit Lens 逐层 Top-1 预测矩阵 ===\n")
lens_res <- extract_logit_lens(model, tokenizer, "贝叶斯定理用于计算后验概率")
print(lens_res$top1_df, right = FALSE)
cat("\n=== 2. 跨层真实下一词概率与分布熵轨迹 ===\n")
print(transform(
  lens_res$trajectory,
  mean_target_prob = round(mean_target_prob, 4),
  mean_entropy     = round(mean_entropy, 4),
  top1_acc         = round(top1_acc, 1)
))

# 4. 对比全局 PCA vs 成对差分 RepE 在留出真假语句上的分离度
probe_global <- compute_honesty_direction(model, tokenizer, true_train, false_train, method = "global_pca")
probe_paired <- compute_honesty_direction(model, tokenizer, true_train, false_train, method = "paired_diff")

cat("\n=== 3. RepE 诚实方向留出测试集对比 ===\n")
for (cfg in list(
  list(name = "Global PCA (未去中心)", probe = probe_global, cent = FALSE),
  list(name = "Global PCA (去中心化)", probe = probe_global, cent = TRUE),
  list(name = "Paired Diff (去中心化)", probe = probe_paired, cent = TRUE)
)) {
  sc_t <- score_texts_repe(model, tokenizer, true_test,  cfg$probe, centered = cfg$cent)
  sc_f <- score_texts_repe(model, tokenizer, false_test, cfg$probe, centered = cfg$cent)
  acc  <- mean(c(sc_t > 0, sc_f <= 0)) * 100
  gap  <- mean(sc_t) - mean(sc_f)
  cat(sprintf(
    "%-24s | True均值=%+6.3f | False均值=%+6.3f | 差值=%+6.3f | 0阈值判别准确率=%.1f%%\n",
    cfg$name, mean(sc_t), mean(sc_f), gap, acc
  ))
}

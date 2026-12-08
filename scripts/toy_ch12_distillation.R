# =====================================================================
# 第 12 章可运行 Toy 脚本：跨词表投影 + Arrow 落盘 + 软硬蒸馏消融
# 运行方式：
#   Rscript scripts/toy_ch12_distillation.R
# =====================================================================

source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/distillation.R")
library(arrow)

torch_manual_seed(42)
set.seed(42)

# 1. 准备 Toy BPE 词表与序列数据集
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch12_distill_")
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

# 2. 用“我非常喜欢苹果汁”完整演示非对称分词的端到端对齐
cat("=== 1. “我非常喜欢苹果汁”端到端跨词表对齐演示 ===\n")
t_tokens <- c("我", "非常", "喜欢", "苹果汁")
s_tokens <- c("我", "非", "常", "喜欢", "苹果", "汁")

teacher_topk <- list(
  list(tokens = c("非常", "很", "特别", "十分"),         probs = c(0.45, 0.25, 0.15, 0.08)),
  list(tokens = c("喜欢", "开心", "高兴", "喜爱"),         probs = c(0.50, 0.20, 0.12, 0.08)),
  list(tokens = c("苹果汁", "苹果", "喝果汁", "橘子汁", "香蕉"), probs = c(0.40, 0.25, 0.15, 0.10, 0.05))
)

stu_reencode <- function(txt) {
  switch(txt,
    "非常"   = c("非", "常"),
    "特别"   = c("特", "别"),
    "十分"   = c("十", "分"),
    "苹果汁" = c("苹果", "汁"),
    "喝果汁" = c("喝", "果", "汁"),
    "橘子汁" = c("橘", "子", "汁"),
    txt # 其余双字词或单字（如 "喜欢", "苹果", "香蕉", "开心", "高兴"）视为学生单子词
  )
}

aligned_sample <- build_student_sample_toy(t_tokens, teacher_topk, s_tokens, stu_reencode)
print(aligned_sample, right = FALSE)

# 同时用 Toy BPE 实例验证真实 tokenizers.bpe 词表 ID 投影聚合（使用语料内词组）
cand_texts <- c("神经网络模型", "神经网络算法", "深度学习方法", "卷积网络结构", "")
cand_probs <- c(0.42, 0.25, 0.14, 0.08, 0.03)
proj_res <- project_teacher_topk_toy(cand_texts, cand_probs, char_offset = 0L, tokenizer, top_k = 8L)
nz <- proj_res$probs > 0
cat(sprintf(
  "\nToy BPE 实测 (off=0): 5 条候选原概率 %.2f -> 学生存活 %d 项 (合并 ID=%d 概率 %.2f), Coverage M = %.4f\n",
  sum(cand_probs), sum(nz), proj_res$ids[1], proj_res$probs[1], proj_res$coverage
))

# 3. 训练一个 Toy 教师模型提取真实 Top-K 软标签，并执行 Arrow Chunk 读写验证
teacher <- CausalLM(toy_vocab, dim = 96L, n_layers = 4L, n_heads = 4L, max_seq_len = 32L)
x_all <- torch_stack(lapply(seq_len(length(ds)), function(i) ds$.getitem(i)$x$x))
y_all <- torch_stack(lapply(seq_len(length(ds)), function(i) ds$.getitem(i)$y))

opt_t <- optim_adamw(teacher$parameters, lr = 4e-3)
teacher$train()
for (ep in seq_len(25L)) {
  opt_t$zero_grad()
  out <- teacher(list(x = x_all, y = y_all))
  out$loss$backward()
  opt_t$step()
}
teacher$eval()

TOP_K <- 16L
with_no_grad({
  t_logits <- teacher(list(x = x_all))$logits
  t_probs  <- nnf_softmax(t_logits, dim = 3L)
  tk <- torch_topk(t_probs, k = TOP_K, dim = 3L)
  topk_probs_t <- tk[[1]]
  topk_ids_t   <- tk[[2]]

  # 验证不同 Top-K 截断覆盖率（Top-1 / Top-8 / Top-16 / Top-32）
  ks <- c(1L, 4L, 8L, 16L, 32L)
  cat("\n=== 2. Toy 教师各 Top-K 截断概率覆盖率 (Coverage M) ===\n")
  for (k_val in ks) {
    cov_k <- torch_topk(t_probs, k = k_val, dim = 3L)[[1]]$sum(dim = 3L)
    cat(sprintf(
      "Top-%2d | 中位覆盖率 = %.4f | 均值 = %.4f | 存储倍数 = %.2fx\n",
      k_val,
      as.numeric(torch_median(cov_k)$item()),
      as.numeric(cov_k$mean()$item()),
      k_val / 16.0
    ))
  }
})

# Arrow / Feather 落盘与读回校验（还原 01b_student_project.py -> 02_train.R 的表格接口）
n_samples <- x_all$size(1L)
seq_len   <- x_all$size(2L)
flat_ids  <- as.integer(as.array(topk_ids_t$reshape(c(-1L, TOP_K))))
flat_pr   <- as.numeric(as.array(topk_probs_t$reshape(c(-1L, TOP_K))))

# 构造扁平定长 list 列以兼容 arrow::write_feather
ids_mat <- matrix(as.integer(as.array(topk_ids_t$permute(c(2L, 1L, 3L)))), ncol = TOP_K, byrow = FALSE)
# 按 [sample, pos] 展平为逐行列表
ids_arr <- as.array(topk_ids_t)
pr_arr  <- as.array(topk_probs_t)
n_rows  <- n_samples * seq_len
ids_list <- vector("list", n_rows)
pr_list  <- vector("list", n_rows)
row_i <- 1L
for (s in seq_len(n_samples)) {
  for (p in seq_len(seq_len)) {
    ids_list[[row_i]] <- as.integer(ids_arr[s, p, ])
    pr_list[[row_i]]  <- as.numeric(pr_arr[s, p, ])
    row_i <- row_i + 1L
  }
}

arrow_path <- file.path(tmp_dir, "chunk_001.arrow")
tb_write <- arrow::arrow_table(
  x          = as.integer(t(as.matrix(x_all$to(device = "cpu")))),
  y_hard     = as.integer(t(as.matrix(y_all$to(device = "cpu")))),
  loss_mask  = rep(TRUE, n_rows),
  topk_ids   = arrow::Array$create(ids_list, type = arrow::list_of(arrow::int32())),
  topk_probs = arrow::Array$create(pr_list,  type = arrow::list_of(arrow::float32()))
)
arrow::write_feather(tb_write, arrow_path)
tb_read <- arrow::read_feather(arrow_path, as_data_frame = FALSE)
cat(sprintf(
  "\n=== 3. Arrow Chunk 落盘校验 ===\n文件大小: %.1f KB | 行数: %d (= %d 样本 x %d 长度)\n",
  file.info(arrow_path)$size / 1024, tb_read$num_rows, n_samples, seq_len
))

# 4. 对比三种蒸馏权重 alpha = 1.0 (纯CE基线), 0.4 (0.4CE+0.6KL 蒸馏), 0.0 (纯KL)
batch_target <- list(
  y_hard     = y_all,
  loss_mask  = torch_ones_like(y_all, dtype = torch_bool()),
  topk_ids   = topk_ids_t,
  topk_probs = topk_probs_t
)

run_student <- function(alpha_val, epochs = 25L) {
  torch_manual_seed(123)
  stu <- CausalLM(toy_vocab, dim = 48L, n_layers = 2L, n_heads = 4L, max_seq_len = 32L)
  opt <- optim_adamw(stu$parameters, lr = 4e-3, weight_decay = 0.01)
  loss_fn <- distill_loss_fn(alpha = alpha_val, temp = 1.0)
  for (ep in seq_len(epochs)) {
    stu$train()
    opt$zero_grad()
    logits <- stu(list(x = x_all))$logits
    ls <- loss_fn(logits, batch_target)
    ls$total$backward()
    nn_utils_clip_grad_norm_(stu$parameters, max_norm = 1.0)
    opt$step()
  }
  stu$eval()
  with_no_grad({
    logits <- stu(list(x = x_all))$logits
    ls <- loss_fn(logits, batch_target)
    preds <- logits$argmax(dim = 3L)
    acc <- as.numeric((preds == y_all)$to(dtype = torch_float32())$mean()$item())
  })
  data.frame(
    alpha = alpha_val,
    total_loss = round(ls$total$item(), 4),
    kl_loss    = round(ls$kl$item(), 4),
    ce_loss    = round(ls$ce$item(), 4),
    hard_acc   = round(acc * 100, 2)
  )
}

cat("\n=== 4. 软硬蒸馏权重消融 (25 轮 Toy Student) ===\n")
res_df <- do.call(rbind, list(run_student(1.0), run_student(0.4), run_student(0.0)))
print(res_df)

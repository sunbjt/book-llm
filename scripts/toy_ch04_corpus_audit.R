# =====================================================================
# 第 4 章可运行 Toy 脚本：PMI 语料审计 + Token 级 Loss 诊断探针
# 运行方式：
#   Rscript scripts/toy_ch04_corpus_audit.R
# =====================================================================

source("R/config.R")
source("R/atomic_blocks.R")
source("R/tokenizer.R")
source("R/corpus_audit.R")

torch_manual_seed(42)

# 1. 读取第 4 章审计示例语料并训练适度合并的 BPE 分词器（保留子词粒度以做 PMI 审计）
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch04_audit_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
writeLines(isolate_punct_spaces(texts), corpus_txt)

# 统计唯一字符数，只允许适度高频词合并（+65 个合并词槽位），避免整句吞并
uniq_chars <- length(unique(unlist(strsplit(paste(texts, collapse = ""), ""))))
target_vocab <- uniq_chars + 20L

tokenizer <- BPETokenizer$new(
  corpus_file = corpus_txt,
  model_file = bpe_file,
  vocab_size = target_vocab
)

# 2. 对编码后的序列执行 PMI 实体与搭配审计
id_list <- lapply(texts, tokenizer$encode)
pmi_dt <- compute_bigram_pmi(
  id_list,
  decode_fn = function(id) tokenizer$decode(id),
  ignore_ids = c(tokenizer$pad_idx, tokenizer$unk_idx, tokenizer$bos_idx, tokenizer$eos_idx),
  min_cooccur = 2L
)

cat(sprintf("\n词表大小: %d | 检出共现 >= 2 次的二元搭配: %d 个\n", target_vocab, nrow(pmi_dt)))
cat("\n=== 高 PMI 低频强绑定实体（潜在知识盲区警示）===\n")
print(head(pmi_dt[Nxy <= 3L, .(entity, tok_x, tok_y, Nx, Ny, Nxy, pmi = round(pmi, 2))], 10))

cat("\n=== 高频共现搭配（对比常规虚词/泛化词与核心术语）===\n")
print(head(pmi_dt[order(-Nxy, -pmi), .(entity, tok_x, tok_y, Nxy, pmi = round(pmi, 2))], 10))

# 3. 构造微型 TransformerBlock 语言模型并训练 25 步（观察尚在学习中的词级误差分布）
seq_len <- 28L
pad_to_len <- function(ids, len, pad_id) {
  if (length(ids) >= len) return(ids[seq_len(len)])
  c(ids, rep(pad_id, len - length(ids)))
}
mat_ids <- do.call(rbind, lapply(id_list, pad_to_len, len = seq_len + 1L, pad_id = tokenizer$pad_idx))
x_mat <- torch_tensor(mat_ids[, 1:seq_len], dtype = torch_long())
y_mat <- torch_tensor(mat_ids[, 2:(seq_len + 1L)], dtype = torch_long())

ToyBackboneLM <- nn_module(
  "ToyBackboneLM",
  initialize = function(vocab_size, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 32L) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    self$layers <- nn_module_list(lapply(
      seq_len(n_layers), function(i) TransformerBlock(dim, n_heads, max_seq_len)
    ))
    self$norm_f <- RMSNorm(dim)
  },
  forward = function(x) {
    h <- self$tok_emb(x)
    for (i in seq_along(self$layers)) h <- self$layers[[i]](h)
    nnf_linear(self$norm_f(h), weight = self$tok_emb$weight)
  }
)

model <- ToyBackboneLM(vocab_size = target_vocab)
opt <- optim_adamw(model$parameters, lr = 0.008)

for (step in seq_len(25L)) {
  opt$zero_grad()
  logits <- model(x_mat)
  loss <- nnf_cross_entropy(logits$view(c(-1, target_vocab)), y_mat$view(-1), ignore_index = tokenizer$pad_idx)
  loss$backward()
  opt$step()
}
cat(sprintf("\n微型模型训练 25 步后整体 Loss: %.4f\n", loss$item()))

# 4. 启动词级错误探针（Token-level Loss Probe）
model$eval()
loss_profile <- probe_token_losses(
  logits_fn = function(x) model(x),
  x_tensor = x_mat,
  y_tensor = y_mat,
  decode_fn = function(id) tokenizer$decode(id),
  ignore_ids = c(tokenizer$pad_idx, tokenizer$bos_idx, tokenizer$eos_idx)
)

cat("\n=== 出现频次 >= 3 且平均预测 Loss 最高的词元（高误差靶点）===\n")
print(head(loss_profile[freq >= 3L, .(token, freq, avg_loss = round(avg_loss, 2), loss_sd = round(loss_sd, 2))], 10))

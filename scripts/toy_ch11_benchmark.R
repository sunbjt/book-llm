# =====================================================================
# 第 11 章可运行 Toy 脚本：1300 题测评集审计 + 长度偏置消融 + 三路接口校验
# 运行方式：
#   Rscript scripts/toy_ch11_benchmark.R
# =====================================================================

source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/lrp_model.R")
source("R/contrastive_model.R")
source("R/eval_benchmark.R")

torch_manual_seed(42)
set.seed(42)

# 1. 读取 14 题真题样本并审计各类别长度跨度
ds <- jsonlite::stream_in(file("data-sample/ch13_toy_benchmark.jsonl"), verbose = FALSE)
audit_df <- do.call(rbind, lapply(seq_len(nrow(ds)), function(i) {
  ch <- ds$choices[[i]]
  ch_len <- nchar(ch)
  ans_idx <- ds$answer[i] + 1L
  data.frame(
    id          = ds$id[i],
    category    = ds$category[i],
    subcategory = ds$subcategory[i],
    difficulty  = ds$difficulty[i],
    depth       = ds$reasoning_depth[i],
    q_chars     = nchar(ds$question[i]),
    min_c_chars = min(ch_len),
    max_c_chars = max(ch_len),
    ans_chars   = ch_len[ans_idx],
    stringsAsFactors = FALSE
  )
}))
cat("=== 1. 抽样评测集结构审计 (ch13_toy_benchmark.jsonl) ===\n")
print(audit_df)

# 2. 构建覆盖样本的 Toy BPE 与 2 层 CausalLM
audit_lines <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
mcq_lines <- unlist(lapply(seq_len(nrow(ds)), function(i) paste0(ds$question[i], unlist(ds$choices[[i]]))))
all_texts <- c(audit_lines, mcq_lines)
all_texts <- all_texts[nzchar(trimws(all_texts))]

tmp_dir <- tempfile("ch11_eval_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_eval.bin")

writeLines(isolate_punct_spaces(all_texts), corpus_txt)
uniq_chars <- length(unique(unlist(strsplit(paste(all_texts, collapse = ""), ""))))
toy_vocab <- uniq_chars + 60L
tokenizer <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = toy_vocab)
invisible(pack_tokens_bin(tokenizer, all_texts, bin_file, block_target = 64L))
ds_bin <- BinDataset(bin_file, seq_len = 64L)

m_causal <- CausalLM(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 128L)
x_all <- torch_stack(lapply(seq_len(length(ds_bin)), function(i) ds_bin$.getitem(i)$x$x))
y_all <- torch_stack(lapply(seq_len(length(ds_bin)), function(i) ds_bin$.getitem(i)$y))

opt <- optim_adamw(m_causal$parameters, lr = 4e-3, weight_decay = 0.01)
m_causal$train()
for (ep in seq_len(15L)) {
  opt$zero_grad()
  out <- m_causal(list(x = x_all, y = y_all))
  out$loss$backward()
  nn_utils_clip_grad_norm_(m_causal$parameters, max_norm = 1.0)
  opt$step()
}
m_causal$eval()

# 3. 长度偏置翻转演示（coreference_00003）
q_demo <- ds$question[2]
ch_demo <- unlist(ds$choices[[2]])
cat("\n=== 2. 单题长度偏差对比: coreference_00003 ===\n")
print(evaluate_question_detail(m_causal, tokenizer, q_demo, ch_demo, "logits"))

ab_res <- evaluate_benchmark_ablation(m_causal, tokenizer, "data-sample/ch13_toy_benchmark.jsonl", "logits")
cat(sprintf(
  "\n未归一化平均选中 Token 数: %.2f (答对 %d/%d) | 长度归一化平均选中 Token 数: %.2f (答对 %d/%d)\n",
  mean(ab_res$pick_raw_len), sum(ab_res$correct_raw), nrow(ab_res),
  mean(ab_res$pick_norm_len), sum(ab_res$correct_norm), nrow(ab_res)
))

# 4. 三路打分接口前向校验
m_lrp <- LRPModel(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 128L)
m_con <- TokenLatentModel(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 128L)
m_lrp$eval(); m_con$eval()
cat("\n=== 3. 三路打分接口前向验证 (coreference_00003) ===\n")
cat("Causal      (logits)     :", round(evaluate_choices(m_causal, tokenizer, q_demo, ch_demo, "logits"), 3), "\n")
cat("LRP         (pred)       :", round(evaluate_choices(m_lrp, tokenizer, q_demo, ch_demo, "pred"), 3), "\n")
cat("Contrastive (cos / temp) :", round(evaluate_choices(m_con, tokenizer, q_demo, ch_demo, "contrastive"), 3), "\n")

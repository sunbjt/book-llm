# =====================================================================
# 第 9 章可运行 Toy 脚本：对比学习参数核验 + Pure InfoNCE vs 混合损失消融
# 运行方式：
#   Rscript scripts/toy_ch09_contrastive.R
# =====================================================================

source("R/config.R")
source("R/count_parameters.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/contrastive_model.R")
library(coro)

torch_manual_seed(42)

# 1. Full 规格参数量校验（15.59 M，含 3 层 Predictor）
full_hp <- get_lab_hparams("full")
m_full <- TokenLatentModel(
  full_hp$vocab_size, full_hp$dim, full_hp$n_layers, full_hp$n_heads, full_hp$seq_len
)
cat("=== Full 规格 TokenLatentModel 参数量 ===\n")
count_parameters(m_full)

# 2. 准备 Toy 数据集
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch09_con_")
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
dl <- dataloader(ds, batch_size = 6L, shuffle = TRUE, drop_last = TRUE)

# 3. 消融实验：Hybrid (InfoNCE + CE 退火) vs Pure InfoNCE (ce_weight = 0)
run_contrastive_ablation <- function(hybrid = TRUE, epochs = 20L) {
  torch_manual_seed(42)
  m <- TokenLatentModel(
    vocab_size = toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L,
    max_seq_len = 32L, temperature = 0.2, ce_weight = if (hybrid) 0.5 else 0.0
  )
  opt <- optim_adamw(m$parameters, lr = 3e-3, weight_decay = 0.01)
  total_steps <- epochs * length(dl)
  step_idx <- 0L

  hist <- vector("list", epochs)
  for (ep in seq_len(epochs)) {
    m$train()
    ep_infonce <- 0; ep_ce <- 0; nb <- 0L
    coro::loop(for (b in dl) {
      nb <- nb + 1L
      step_idx <- step_idx + 1L
      w_ce <- if (hybrid) ce_weight_cosine(step_idx, total_steps, 0.5, 0.05) else 0.0

      opt$zero_grad()
      out <- m(list(x = b$x$x, y = b$y), detach_target = hybrid, cur_ce_weight = w_ce)
      out$loss$backward()
      nn_utils_clip_grad_norm_(m$parameters, max_norm = 1.0)
      opt$step()

      ep_infonce <- ep_infonce + out$contrastive$item()
      ep_ce <- ep_ce + out$ce$item()
    })
    hist[[ep]] <- data.frame(epoch = ep, infonce = ep_infonce / nb, ce = ep_ce / nb)
  }

  # 取一个固定 Batch 观察末轮 [B, B] 对比相似度对角线与非对角线均值
  b_probe <- ds$.getitem(1L)
  x_probe <- torch_stack(lapply(1:6, function(i) ds$.getitem(i)$x$x))
  y_probe <- torch_stack(lapply(1:6, function(i) ds$.getitem(i)$y))
  m$eval()
  with_no_grad({
    out_p <- m(list(x = x_probe, y = y_probe), detach_target = hybrid)
    sim_mat <- as.matrix(out_p$sim_sample$to(device = "cpu"))
  })
  diag_mean <- mean(diag(sim_mat))
  off_vals <- sim_mat[row(sim_mat) != col(sim_mat) & sim_mat > -50]
  off_mean <- mean(off_vals)

  list(
    history = do.call(rbind, hist),
    sim_mat = sim_mat,
    diag_mean = diag_mean,
    off_mean = off_mean
  )
}

res_hybrid <- run_contrastive_ablation(hybrid = TRUE)
res_pure   <- run_contrastive_ablation(hybrid = FALSE)

cat("\n=== 20 轮消融对比：Hybrid (InfoNCE+CE退火) vs Pure InfoNCE ===\n")
cat(sprintf("Hybrid      | InfoNCE: %.4f | CE: %.4f | 正样本对角均值: %.2f vs 负样本均值: %.2f\n",
            tail(res_hybrid$history$infonce, 1), tail(res_hybrid$history$ce, 1),
            res_hybrid$diag_mean, res_hybrid$off_mean))
cat(sprintf("PureInfoNCE | InfoNCE: %.4f | CE: %.4f | 正样本对角均值: %.2f vs 负样本均值: %.2f\n",
            tail(res_pure$history$infonce, 1), tail(res_pure$history$ce, 1),
            res_pure$diag_mean, res_pure$off_mean))

# =====================================================================
# 第 10 章可运行 Toy 脚本：JEPA 参数解剖 + 纯 JEPA 坍塌与 VICReg/CE 挽救对照
# 运行方式：
#   Rscript scripts/toy_ch10_jepa.R
# =====================================================================

source("R/config.R")
source("R/count_parameters.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/jepa_model.R")
library(coro)

# 1. Full 规格参数量校验（总 26.43 M / 可训练 16.59 M）
full_hp <- get_lab_hparams("full")
m_full <- JEPA_VQ(
  full_hp$vocab_size, full_hp$dim, full_hp$n_layers,
  full_hp$n_heads, full_hp$seq_len, num_clusters = 4096L
)
cat("=== Full 规格 JEPA_VQ 参数量 ===\n")
count_parameters(m_full)

# 2. 准备 Toy 数据集
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch10_jepa_")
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

# 3. 三路消融实验：Pure JEPA vs +VICReg vs +VICReg + 20% CE Anchor
run_jepa_ablation <- function(label, use_vicreg, ce_coef, epochs = 16L) {
  torch_manual_seed(42)
  m <- JEPA_VQ(
    vocab_size = toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L,
    max_seq_len = 32L, num_clusters = 128L,
    use_vicreg = use_vicreg, ce_coef = ce_coef
  )
  jepa_ema_sync(m)

  active_params <- Filter(function(p) p$requires_grad, m$parameters)
  opt <- optim_adamw(active_params, lr = 3e-3, weight_decay = 0.01)

  hist <- vector("list", epochs)
  for (ep in seq_len(epochs)) {
    m$train()
    s_pred <- 0; s_std <- 0; s_ce <- 0; nb <- 0L
    coro::loop(for (b in dl) {
      nb <- nb + 1L
      opt$zero_grad()
      out <- m(list(x = b$x$x, y = b$y))
      out$loss$backward()
      nn_utils_clip_grad_norm_(active_params, max_norm = 1.0)
      opt$step()
      jepa_ema_update(m, tau = 0.99)

      s_pred <- s_pred + out$pred_loss$item()
      s_std  <- s_std  + out$mean_std
      s_ce   <- s_ce   + out$ce_loss$item()
    })
    hist[[ep]] <- data.frame(
      epoch = ep, setting = label,
      pred_mse = s_pred / nb,
      feat_std = s_std / nb,
      ce_loss  = s_ce / nb
    )
  }
  do.call(rbind, hist)
}

res_pure   <- run_jepa_ablation("A. Pure JEPA (无VICReg/无CE)", FALSE, 0.0)
res_vicreg <- run_jepa_ablation("B. JEPA + VICReg (无CE锚定)", TRUE,  0.0)
res_full   <- run_jepa_ablation("C. 完整 JEPA (VICReg + 0.2 CE)", TRUE, 0.2)

cat("\n=== 16 轮三路防坍塌消融末轮读数 ===\n")
for (df in list(res_pure, res_vicreg, res_full)) {
  last <- tail(df, 1)
  cat(sprintf("%-30s | 预测MSE: %.4f | 特征标准差: %.3f | 词表CE Loss: %.3f\n",
              last$setting, last$pred_mse, last$feat_std, last$ce_loss))
}

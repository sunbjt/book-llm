# =====================================================================
# 第 8 章可运行 Toy 脚本：LRP 参数解剖 + 零初始化验证 + delta_h 演化追踪
# 运行方式：
#   Rscript scripts/toy_ch08_lrp.R
# =====================================================================

source("R/config.R")
source("R/count_parameters.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/decode_only_gqa.R")
source("R/lrp_model.R")
library(coro)

torch_manual_seed(42)

# 1. Full 规格参数量校验（15.28 M，仅比 Causal LM 多 0.21 M Predictor）
full_hp <- get_lab_hparams("full")
m_lrp_full <- LRPModel(
  full_hp$vocab_size, full_hp$dim, full_hp$n_layers, full_hp$n_heads, full_hp$seq_len
)
cat("=== Full 规格 LRPModel 参数量 ===\n")
count_parameters(m_lrp_full)

# 2. 验证第 0 步恒等映射特性：delta_h 严格为 0
x_check <- torch_randint(1L, 128L, size = c(2L, 16L), dtype = torch_long())
m_lrp_zero <- LRPModel(128L, 64L, 2L, 4L, 32L)
m_lrp_zero$eval()
with_no_grad({
  out0 <- m_lrp_zero(list(x = x_check))
  delta_max <- as.numeric(out0$delta_h$abs()$max())
  id_diff   <- as.numeric((out0$pred - out0$h)$abs()$max())
})
cat(sprintf("\n第 0 步恒等映射检验 | max|delta_h| = %.2e | max|pred - h| = %.2e\n",
            delta_max, id_diff))

# 3. 对比训练 Toy Causal LM / Decode-Only (GQA) / LRP，并记录残差比值 ||delta_h|| / ||h||
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch08_lrp_")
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

train_toy_model <- function(model, epochs = 20L, track_delta = FALSE, seed = 1L) {
  set.seed(seed)
  torch_manual_seed(seed)
  dl <- dataloader(ds, batch_size = 4L, shuffle = TRUE, drop_last = FALSE)
  opt <- optim_adamw(model$parameters, lr = 3e-3, weight_decay = 0.01)
  hist <- vector("list", epochs)
  for (ep in seq_len(epochs)) {
    model$train()
    ep_loss <- 0; ep_ratio <- 0; nb <- 0L
    coro::loop(for (b in dl) {
      nb <- nb + 1L
      opt$zero_grad()
      out <- model(list(x = b$x$x, y = b$y))
      out$loss$backward()
      nn_utils_clip_grad_norm_(model$parameters, max_norm = 1.0)
      opt$step()
      ep_loss <- ep_loss + out$loss$item()
      if (track_delta) {
        r <- as.numeric((out$delta_h$norm() / (out$h$norm() + 1e-8))$item())
        ep_ratio <- ep_ratio + r
      }
    })
    hist[[ep]] <- data.frame(
      epoch = ep,
      loss = ep_loss / nb,
      delta_ratio = if (track_delta) ep_ratio / nb else NA_real_
    )
  }
  do.call(rbind, hist)
}

torch_manual_seed(1L)
h_causal <- train_toy_model(CausalLM(toy_vocab, 64L, 2L, 4L, 32L), epochs = 20L, track_delta = FALSE, seed = 1L)

torch_manual_seed(1L)
h_gqa <- train_toy_model(GQALM(toy_vocab, 64L, 2L, 4L, 32L, n_kv_heads = 2L, multiple_of = 32L), epochs = 20L, track_delta = FALSE, seed = 1L)

torch_manual_seed(1L)
h_lrp <- train_toy_model(LRPModel(toy_vocab, 64L, 2L, 4L, 32L), epochs = 20L, track_delta = TRUE, seed = 1L)

cat("\n=== Toy 20 轮对比 (Causal LM vs Decode-Only GQA vs LRP) ===\n")
cat(sprintf("Causal LM      末轮 Loss: %.4f\n", tail(h_causal$loss, 1)))
cat(sprintf("Decode-Only    末轮 Loss: %.4f\n", tail(h_gqa$loss, 1)))
cat(sprintf("LRP            末轮 Loss: %.4f | 残差增量比 ||delta_h||/||h||: %.3f -> %.3f\n",
            tail(h_lrp$loss, 1), h_lrp$delta_ratio[1], tail(h_lrp$delta_ratio, 1)))

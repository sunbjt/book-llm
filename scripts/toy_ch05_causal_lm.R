# =====================================================================
# 第 5 章可运行 Toy 脚本：Pretrain (luz + WSD) -> SFT (loss_mask) -> 采样推理
# 运行方式：
#   Rscript scripts/toy_ch05_causal_lm.R
# =====================================================================

source("R/config.R")
source("R/tokenizer.R")
source("R/schedulers.R")
source("R/causal_lm.R")
library(luz)
library(coro)
library(jsonlite)

torch_manual_seed(42)
env <- detect_lab_env()

# 1. 准备 Toy 分词器与全局 Packing 二进制预训练数据
pretrain_texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
pretrain_texts <- pretrain_texts[nzchar(trimws(pretrain_texts))]

sft_lines <- readLines("data-sample/ch05_toy_sft.jsonl", warn = FALSE)
sft_df <- do.call(rbind, lapply(sft_lines, function(l) as.data.frame(fromJSON(l))))

all_texts <- c(pretrain_texts, sft_df$instruction, sft_df$output)
tmp_dir <- tempfile("ch05_causal_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_pretrain.bin")

writeLines(isolate_punct_spaces(all_texts), corpus_txt)
uniq_chars <- length(unique(unlist(strsplit(paste(all_texts, collapse = ""), ""))))
toy_vocab <- uniq_chars + 45L

tokenizer <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = toy_vocab)
pack_res <- pack_tokens_bin(tokenizer, pretrain_texts, bin_file, block_target = 32L)
cat(sprintf("Toy 预训练二进制流打包完成：%d 块 (SEQ_LEN=32)\n", pack_res$blocks))

# 2. 使用 luz 声明式框架完成预训练（WSD 调度 + 梯度裁剪 + 分组优化器）
pre_ds <- BinDataset(bin_file, seq_len = 32L)
pre_dl <- dataloader(pre_ds, batch_size = 4L, shuffle = TRUE, drop_last = FALSE)

train_epochs <- 12L
total_steps <- train_epochs * length(pre_dl)
batch_losses <- numeric(0)

luz_cb_record <- luz_callback(
  "record_loss",
  on_train_batch_end = function() {
    batch_losses <<- c(batch_losses, as.numeric(ctx$loss[[1]]))
  }
)

luz_cb_clip <- luz_callback(
  "clip_grad",
  on_backward_end = function() {
    nn_utils_clip_grad_norm_(ctx$model$parameters, max_norm = 1.0)
  }
)

fitted <- CausalLM |>
  setup(
    loss = function(output, target) output$loss,
    optimizer = custom_grouped_optim
  ) |>
  set_hparams(
    vocab_size = toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 64L
  ) |>
  set_opt_hparams(lr = 3e-3, emb_lr = 1e-3, weight_decay = 0.01) |>
  fit(
    data = pre_dl,
    epochs = train_epochs,
    callbacks = list(
      luz_callback_lr_scheduler(
        torch::lr_lambda,
        lr_lambda = function(step) wsd_multiplier(step, total_steps, 0.15, 0.25),
        call_on = "on_train_batch_end"
      ),
      luz_cb_record(),
      luz_cb_clip()
    ),
    verbose = FALSE
  )

cat(sprintf("Pretrain 完成 | 初始 Batch Loss: %.3f -> 末轮均值: %.3f\n",
            batch_losses[1], mean(tail(batch_losses, length(pre_dl)))))

# 3. 监督微调（SFT）：展示 loss_mask 仅计算回答区域交叉熵
model <- fitted$model$to(device = env$device)
sft_ds <- GenerativeSFTDataset(sft_df$instruction, sft_df$output, tokenizer, max_len = 48L)
sft_dl <- dataloader(sft_ds, batch_size = 4L, shuffle = TRUE)

sample_item <- sft_ds$.getitem(1L)
cat(sprintf("SFT 样本 1 | 总长: %d | loss_mask 激活位数 (仅回答+EOS): %d\n",
            sample_item$x$size(1), as.integer(sample_item$loss_mask$sum()$item())))

sft_opt <- optim_adamw(model$parameters, lr = 3e-3, weight_decay = 0.01)
for (epoch in seq_len(15L)) {
  model$train()
  ep_loss <- 0; nb <- 0L
  coro::loop(for (batch in sft_dl) {
    nb <- nb + 1L
    sft_opt$zero_grad()
    out <- model(list(
      x = batch$x$to(device = env$device),
      y = batch$y$to(device = env$device),
      loss_mask = batch$loss_mask$to(device = env$device)
    ))
    out$loss$backward()
    nn_utils_clip_grad_norm_(model$parameters, max_norm = 1.0)
    sft_opt$step()
    ep_loss <- ep_loss + out$loss$item()
  })
  if (epoch %in% c(1L, 5L, 15L)) {
    cat(sprintf("SFT Epoch %2d | Loss: %.4f\n", epoch, ep_loss / nb))
  }
}

# 4. SFT 推理生成
ans <- generate_causal_text(
  model, tokenizer,
  prompt = "什么是贝叶斯定理？",
  max_new_tokens = 28L, max_seq_len = 48L,
  temperature = 0.3, top_k = 5L, rep_penalty = 1.1,
  device = env$device
)
cat("SFT 问答测试 | 问: 什么是贝叶斯定理？\n答:", ans, "\n")

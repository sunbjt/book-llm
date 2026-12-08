# =====================================================================
# 经典因果语言模型（CausalLM）、数据集与采样推理模块
# 原仓库对应：stat-llm-lab/causal_lm/CausalLM_model.R, 01_pretrain.R,
#            03_causal_sft_train.R, 04_causal_sft_inference.R
# =====================================================================

library(torch)
source("R/atomic_blocks.R")

CausalLM <- nn_module(
  "CausalLM",
  initialize = function(vocab_size, dim, n_layers, n_heads, max_seq_len) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    self$layers <- nn_module_list(lapply(
      seq_len(n_layers),
      function(i) TransformerBlock(dim, n_heads, max_seq_len)
    ))
    self$norm_f <- RMSNorm(dim)

    # 1. 基础权重初始化：正态分布 N(0, 0.02^2)
    self$apply(function(m) {
      if (inherits(m, c("nn_linear", "nn_embedding"))) {
        nn_init_normal_(m$weight, mean = 0, std = 0.02)
      }
    })

    # 2. 残差输出投影缩放：防止 L 层残差叠加导致方差爆炸
    res_std <- 0.02 / sqrt(2 * n_layers)
    for (i in seq_len(n_layers)) {
      nn_init_normal_(self$layers[[i]]$out_proj$weight, std = res_std)
      nn_init_normal_(self$layers[[i]]$w3$weight, std = res_std)
    }
  },

  forward = function(input_data, output_hidden_states = FALSE, logit_lens = FALSE) {
    x <- input_data$x
    y <- input_data$y
    loss_mask <- input_data$loss_mask
    device <- x$device

    h <- self$tok_emb(x)
    layer_logits <- list()

    if (logit_lens) {
      layer_logits[["Layer_0 (Emb)"]] <- nnf_linear(self$norm_f(h), weight = self$tok_emb$weight)
    }

    for (i in seq_along(self$layers)) {
      h <- self$layers[[i]](h)
      if (logit_lens) {
        layer_logits[[paste0("Layer_", i)]] <- nnf_linear(self$norm_f(h), weight = self$tok_emb$weight)
      }
    }

    hidden_states_raw <- h
    h <- self$norm_f(h)

    # 权重共享（Weight Tying）：复用 tok_emb 作为词表输出投影
    logits <- nnf_linear(h, weight = self$tok_emb$weight)

    output <- list(logits = logits)
    if (output_hidden_states) output$hidden_states <- hidden_states_raw
    if (logit_lens) output$layer_logits <- layer_logits

    if (!is.null(y)) {
      logits_flat <- logits$view(c(-1, logits$size(-1)))
      y_flat <- y$view(c(-1))

      if (!is.null(loss_mask)) {
        mask_flat <- loss_mask$view(c(-1))
        logits_flat <- logits_flat[mask_flat, ]
        y_flat <- y_flat[mask_flat]
      }

      if (logits_flat$size(1) == 0L) {
        output$loss <- torch_tensor(0, requires_grad = self$training, device = device)
      } else {
        output$loss <- nnf_cross_entropy(logits_flat, y_flat)
      }
    }

    output
  }
)

#' 对齐版二进制预训练数据集：O(1) 字节寻址读取 uint16 块并错位切分 (x, y)
BinDataset <- dataset(
  name = "BinDataset",
  initialize = function(bin_file, seq_len = 512L, bytes_per_token = 2L) {
    self$bin_file <- bin_file
    self$seq_len <- as.integer(seq_len)
    self$bytes_per_token <- as.integer(bytes_per_token)

    total_bytes <- file.info(bin_file)$size
    total_tokens <- total_bytes / self$bytes_per_token
    self$num_batches <- as.integer(floor(total_tokens / self$seq_len))
  },

  .getitem = function(i) {
    start_token <- (i - 1L) * self$seq_len
    offset_bytes <- start_token * self$bytes_per_token

    con <- file(self$bin_file, "rb")
    seek(con, where = offset_bytes, origin = "start")
    chunk <- readBin(con, what = "integer", n = self$seq_len,
                     size = self$bytes_per_token, signed = FALSE, endian = "little")
    close(con)

    x <- torch_tensor(chunk[1:(self$seq_len - 1L)], dtype = torch_long())
    y <- torch_tensor(chunk[2:self$seq_len], dtype = torch_long())
    list(x = list(x = x, y = y), y = y)
  },

  .length = function() self$num_batches
)

#' 监督微调（SFT）数据集：构造 loss_mask 仅对回答部分计算交叉熵
GenerativeSFTDataset <- dataset(
  name = "GenerativeSFTDataset",
  initialize = function(prompts, responses, tokenizer, max_len = 512L) {
    self$prompts <- prompts
    self$responses <- responses
    self$tokenizer <- tokenizer
    self$max_len <- as.integer(max_len)
  },

  .getitem = function(i) {
    p_ids <- c(self$tokenizer$bos_idx, self$tokenizer$encode_raw(self$prompts[i])[[1]])
    r_ids <- c(self$tokenizer$encode_raw(self$responses[i])[[1]], self$tokenizer$eos_idx)

    full_seq <- c(p_ids, r_ids)
    n_seq <- length(full_seq)

    x_ids <- full_seq[1:(n_seq - 1L)]
    y_ids <- full_seq[2:n_seq]

    # Prompt 预测位置置 FALSE，仅 Response（含 EOS）置 TRUE
    mask <- c(rep(FALSE, length(p_ids) - 1L), rep(TRUE, length(r_ids)))

    pad_len <- self$max_len - length(x_ids)
    if (pad_len > 0L) {
      pad_id <- self$tokenizer$pad_idx
      x_ids <- c(x_ids, rep(pad_id, pad_len))
      y_ids <- c(y_ids, rep(pad_id, pad_len))
      mask  <- c(mask,  rep(FALSE, pad_len))
    } else {
      x_ids <- x_ids[seq_len(self$max_len)]
      y_ids <- y_ids[seq_len(self$max_len)]
      mask  <- mask[seq_len(self$max_len)]
    }

    list(
      x = torch_tensor(x_ids, dtype = torch_long()),
      y = torch_tensor(y_ids, dtype = torch_long()),
      loss_mask = torch_tensor(mask, dtype = torch_bool())
    )
  },

  .length = function() length(self$prompts)
)

#' 温度缩放 + Top-K 截断 + 滑动窗口重复惩罚采样
sample_with_penalty <- function(logits, current_ids,
                                top_k = 20L, rep_penalty = 1.15, window_size = 256L) {
  recent_ids <- tail(current_ids, window_size)
  for (id in unique(recent_ids)) {
    val <- logits[id]$item()
    # 正值除惩罚系数、负值乘惩罚系数，确保两者皆降低概率
    logits[id] <- if (val > 0) val / rep_penalty else val * rep_penalty
  }

  if (length(logits) > top_k) {
    kth <- torch_topk(logits, k = top_k)[[1]][top_k]$item()
    logits[logits < kth] <- -Inf
  }

  probs <- nnf_softmax(logits, dim = -1)
  as.integer(torch_multinomial(probs, num_samples = 1L)$item())
}

#' 自回归文本生成闭环
generate_causal_text <- function(model, tokenizer, prompt,
                                 max_new_tokens = 32L, max_seq_len = 512L,
                                 temperature = 0.6, top_k = 20L,
                                 rep_penalty = 1.15, device = torch_device("cpu")) {
  model$eval()
  raw_ids <- tokenizer$encode_raw(prompt)[[1]]
  current_ids <- c(tokenizer$bos_idx, raw_ids)
  gen_ids <- integer(0)

  with_no_grad({
    for (step in seq_len(max_new_tokens)) {
      input_seq <- tail(current_ids, max_seq_len - 1L)
      x_tensor <- torch_tensor(input_seq, dtype = torch_long(), device = device)$unsqueeze(1)
      out <- model(list(x = x_tensor, y = NULL, loss_mask = NULL))

      logits_vec <- out$logits[1, out$logits$size(2), ] / temperature
      next_id <- sample_with_penalty(logits_vec, current_ids, top_k = top_k, rep_penalty = rep_penalty)

      if (next_id == tokenizer$eos_idx) break
      current_ids <- c(current_ids, next_id)
      gen_ids <- c(gen_ids, next_id)
    }
  })

  if (length(gen_ids) == 0L) return("")
  tokenizer$decode(gen_ids)
}

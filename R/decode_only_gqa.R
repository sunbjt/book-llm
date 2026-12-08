# =====================================================================
# 工业加速版 Decode-Only 模块：GQA + KV Cache + 分组权重衰减 + 梯度累加
# 原仓库对应：stat-llm-lab/decode_only/Block_GQA_KVcache.R,
#            decode_only_model.R, 01_pretrain.R, 02_inference.R
# =====================================================================

library(torch)
source("R/atomic_blocks.R")

#' 升级版 Transformer Block：支持 GQA (Grouped-Query Attention) 与 KV Cache
GQABlock <- nn_module(
  "GQABlock",
  initialize = function(dim, n_heads, max_seq_len = 1024L,
                        n_kv_heads = NULL, multiple_of = 64L) {
    self$norm1 <- RMSNorm(dim)
    self$n_heads <- as.integer(n_heads)
    self$n_kv_heads <- if (is.null(n_kv_heads)) self$n_heads else as.integer(n_kv_heads)
    self$head_dim <- dim %/% self$n_heads

    if (self$n_heads %% self$n_kv_heads != 0L) {
      stop("n_heads 必须能被 n_kv_heads 整除。")
    }

    # K, V 投影矩阵按 n_kv_heads 缩小，同步减少参数与推理期 KV 显存占用
    self$q_proj   <- nn_linear(dim, self$n_heads * self$head_dim, bias = FALSE)
    self$k_proj   <- nn_linear(dim, self$n_kv_heads * self$head_dim, bias = FALSE)
    self$v_proj   <- nn_linear(dim, self$n_kv_heads * self$head_dim, bias = FALSE)
    self$out_proj <- nn_linear(dim, dim, bias = FALSE)

    self$rope <- RoPE(self$head_dim, max_seq_len)
    self$norm2 <- RMSNorm(dim)

    # SwiGLU 隐层向上对齐至 multiple_of 倍数，契合 GPU Tensor Core 访存对齐
    raw_hidden <- dim * 8 / 3
    dim_hidden <- as.integer(multiple_of * ceiling(raw_hidden / multiple_of))
    self$w1 <- nn_linear(dim, dim_hidden, bias = FALSE)
    self$w2 <- nn_linear(dim, dim_hidden, bias = FALSE)
    self$w3 <- nn_linear(dim_hidden, dim, bias = FALSE)
  },

  forward = function(x, past_kv = NULL) {
    # x: [B, S, D]
    B <- x$size(1); S <- x$size(2); D <- x$size(3)
    h_norm <- self$norm1(x)

    q <- self$q_proj(h_norm)$view(c(B, S, self$n_heads,    self$head_dim))$transpose(2, 3)$contiguous()
    k <- self$k_proj(h_norm)$view(c(B, S, self$n_kv_heads, self$head_dim))$transpose(2, 3)$contiguous()
    v <- self$v_proj(h_norm)$view(c(B, S, self$n_kv_heads, self$head_dim))$transpose(2, 3)$contiguous()

    # 若存在历史缓存，必须按历史长度 offset 旋转当前位置
    seq_offset <- if (!is.null(past_kv)) past_kv$k$size(3) else 0L
    rope_out <- self$rope(q, k, offset = seq_offset)
    q <- rope_out$q
    k <- rope_out$k

    # 在 repeat_interleave 展开前拼接并保存压缩态 KV Cache，节省显存
    if (!is.null(past_kv)) {
      k <- torch_cat(list(past_kv$k, k), dim = 3L)
      v <- torch_cat(list(past_kv$v, v), dim = 3L)
    }
    present_kv <- list(k = k, v = v)

    # GQA 头维度广播对齐
    num_groups <- self$n_heads %/% self$n_kv_heads
    if (num_groups > 1L) {
      k <- k$repeat_interleave(num_groups, dim = 2L)
      v <- v$repeat_interleave(num_groups, dim = 2L)
    }

    orig_dtype <- q$dtype
    use_fp16_sdpa <- (q$device$type != "cpu") && (orig_dtype == torch_float32())
    if (use_fp16_sdpa) {
      q <- q$to(dtype = torch_float16())
      k <- k$to(dtype = torch_float16())
      v <- v$to(dtype = torch_float16())
    }

    # 关键细节：单步 Decode (S == 1) 时必须关闭 is_causal，否则会遮蔽历史缓存位置
    use_causal <- S > 1L
    attn_out <- torch_scaled_dot_product_attention(
      query = q, key = k, value = v, attn_mask = NULL, is_causal = use_causal
    )
    attn_out <- attn_out$to(dtype = orig_dtype)$transpose(2, 3)$reshape(c(B, S, D))

    x <- x + self$out_proj(attn_out)
    h_norm2 <- self$norm2(x)
    ffn_out <- self$w3(nnf_silu(self$w1(h_norm2)) * self$w2(h_norm2))

    list(hidden_states = x + ffn_out, present_kv = present_kv)
  }
)

#' 支持 GQA 与 KV Cache 的工业加速版 Causal LM
GQALM <- nn_module(
  "GQALM",
  initialize = function(vocab_size, dim, n_layers, n_heads,
                        max_seq_len = 1024L, n_kv_heads = NULL, multiple_of = 64L) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    self$layers <- nn_module_list(lapply(
      seq_len(n_layers),
      function(i) GQABlock(dim, n_heads, max_seq_len, n_kv_heads, multiple_of)
    ))
    self$norm_f <- RMSNorm(dim)

    self$apply(function(m) {
      if (inherits(m, c("nn_linear", "nn_embedding"))) {
        nn_init_normal_(m$weight, mean = 0, std = 0.02)
      }
    })
    res_std <- 0.02 / sqrt(2 * n_layers)
    for (i in seq_len(n_layers)) {
      nn_init_normal_(self$layers[[i]]$out_proj$weight, std = res_std)
      nn_init_normal_(self$layers[[i]]$w3$weight, std = res_std)
    }
  },

  forward = function(input_data, use_cache = FALSE, past_key_values = NULL) {
    x <- input_data$x
    y <- input_data$y
    loss_mask <- input_data$loss_mask
    device <- x$device

    h <- self$tok_emb(x)
    presents <- list()

    for (i in seq_along(self$layers)) {
      layer_past <- if (!is.null(past_key_values)) past_key_values[[i]] else NULL
      layer_out <- self$layers[[i]](h, past_kv = layer_past)
      h <- layer_out$hidden_states
      if (use_cache) presents[[i]] <- layer_out$present_kv
    }

    h <- self$norm_f(h)
    logits <- nnf_linear(h, weight = self$tok_emb$weight)

    res <- list(logits = logits)
    if (use_cache) res$past_key_values <- presents

    if (!is.null(y)) {
      logits_flat <- logits$view(c(-1, logits$size(-1)))
      y_flat <- y$view(c(-1))
      if (!is.null(loss_mask)) {
        mask_flat <- loss_mask$view(c(-1))
        logits_flat <- logits_flat[mask_flat, ]
        y_flat <- y_flat[mask_flat]
      }
      res$loss <- if (logits_flat$size(1) == 0L) {
        torch_tensor(0, requires_grad = self$training, device = device)
      } else {
        nnf_cross_entropy(logits_flat, y_flat)
      }
    }

    res
  }
)

#' 按参数维度分离 Weight Decay：二维矩阵施加正则，1D 归一化与词嵌入免除衰减
optim_weight_decay_groups <- function(params, lr = 3e-4, weight_decay = 0.05) {
  no_decay_names <- grep("norm|bias|tok_emb", names(params), value = TRUE)
  decay_names <- setdiff(names(params), no_decay_names)

  grouped <- list()
  if (length(decay_names) > 0L) {
    grouped[[length(grouped) + 1L]] <- list(params = params[decay_names], weight_decay = weight_decay, lr = lr)
  }
  if (length(no_decay_names) > 0L) {
    grouped[[length(grouped) + 1L]] <- list(params = params[no_decay_names], weight_decay = 0.0, lr = lr)
  }
  optim_adamw(grouped)
}

#' 贪婪解码（开启 KV Cache：Prefill + 单步 Decode）
generate_greedy_kv_cache <- function(model, prompt_ids, max_new_tokens = 32L,
                                     device = torch_device("cpu")) {
  model$eval()
  all_ids <- as.integer(prompt_ids)
  last_logits <- NULL

  with_no_grad({
    # 1. Prefill：一次性消化 Prompt 建立初始缓存
    x_prefill <- torch_tensor(all_ids, dtype = torch_long(), device = device)$unsqueeze(1)
    out <- model(list(x = x_prefill), use_cache = TRUE)
    past_kv <- out$past_key_values
    last_logits <- out$logits[1, out$logits$size(2), ]
    next_id <- as.integer(torch_argmax(last_logits)$item())
    all_ids <- c(all_ids, next_id)

    # 2. Decode：每步仅喂入最新 1 个 Token
    if (max_new_tokens >= 2L) {
      for (step in 2:max_new_tokens) {
        x_step <- torch_tensor(next_id, dtype = torch_long(), device = device)$unsqueeze(1)
        out <- model(list(x = x_step), use_cache = TRUE, past_key_values = past_kv)
        past_kv <- out$past_key_values
        last_logits <- out$logits[1, 1, ]
        next_id <- as.integer(torch_argmax(last_logits)$item())
        all_ids <- c(all_ids, next_id)
      }
    }
  })

  list(ids = all_ids, last_logits = last_logits)
}

#' 对照组：无缓存全序列重算贪婪解码
generate_greedy_no_cache <- function(model, prompt_ids, max_new_tokens = 32L,
                                     device = torch_device("cpu")) {
  model$eval()
  all_ids <- as.integer(prompt_ids)
  last_logits <- NULL

  with_no_grad({
    for (step in seq_len(max_new_tokens)) {
      x_full <- torch_tensor(all_ids, dtype = torch_long(), device = device)$unsqueeze(1)
      out <- model(list(x = x_full), use_cache = FALSE)
      last_logits <- out$logits[1, out$logits$size(2), ]
      next_id <- as.integer(torch_argmax(last_logits)$item())
      all_ids <- c(all_ids, next_id)
    }
  })

  list(ids = all_ids, last_logits = last_logits)
}

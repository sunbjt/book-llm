# =====================================================================
# 混合专家模型（DeepSeek-MoE 风格共享+路由双轨 & 稠密计算优化版）
# 原仓库对应：stat-llm-lab/moe/moe_model.R, diagnose_routing.R
# =====================================================================

library(torch)
source("R/atomic_blocks.R")

#' 独立专家网络（SwiGLU 前馈结构）
MoEExpert <- nn_module(
  "MoEExpert",
  initialize = function(dim, dim_hidden) {
    self$w1 <- nn_linear(dim, dim_hidden, bias = FALSE)
    self$w2 <- nn_linear(dim, dim_hidden, bias = FALSE)
    self$w3 <- nn_linear(dim_hidden, dim, bias = FALSE)
  },
  forward = function(x) {
    gate <- nnf_silu(self$w1(x))
    self$w3(gate * self$w2(x))
  }
)

#' 稠密计算版双轨 MoE 层：Shared Expert + Top-K Routed Experts + L_aux
MoELayer <- nn_module(
  "MoELayer",
  initialize = function(dim, dim_hidden, num_experts = 4L, top_k = 1L,
                        aux_coef = 0.01, dim_hidden_routed = NULL, multiple_of = 64L) {
    self$num_experts <- as.integer(num_experts)
    self$top_k <- as.integer(top_k)
    self$aux_coef <- aux_coef

    self$dim_hidden_routed <- if (is.null(dim_hidden_routed)) {
      as.integer(multiple_of * ceiling((dim * 4 / 3) / multiple_of))
    } else {
      as.integer(dim_hidden_routed)
    }

    self$router <- nn_linear(dim, self$num_experts, bias = FALSE)
    self$experts <- nn_module_list(lapply(
      seq_len(self$num_experts),
      function(i) MoEExpert(dim, self$dim_hidden_routed)
    ))
    self$shared_expert <- MoEExpert(dim, dim_hidden)

    self$last_routing_indices <- NULL
    self$last_routing_weights <- NULL
  },

  forward = function(x) {
    B <- x$size(1); S <- x$size(2); D <- x$size(3)
    N <- B * S
    x_flat <- x$view(c(-1, D)) # [N, D]

    # 1. 门控路由打分与 Top-K 选择
    router_logits <- self$router(x_flat)$to(dtype = torch_float32())
    routing_weights <- nnf_softmax(router_logits, dim = -1)

    topk_out <- torch_topk(routing_weights$detach(), k = self$top_k, dim = -1)
    routing_indices <- topk_out[[2]] # [N, top_k]

    routing_weights_topk <- routing_weights$gather(dim = -1, index = routing_indices)
    routing_weights_topk <- routing_weights_topk / routing_weights_topk$sum(dim = -1, keepdim = TRUE)
    routing_weights_topk <- routing_weights_topk$to(dtype = x$dtype)

    self$last_routing_indices <- routing_indices$detach()
    self$last_routing_weights <- routing_weights$detach()

    # 2. 负载均衡辅助损失: alpha * E * sum(f_i * P_i)
    aux_loss <- if (self$training && self$aux_coef > 0) {
      expert_counts <- nnf_one_hot(routing_indices, num_classes = self$num_experts)$
        to(dtype = torch_float32())$sum(dim = c(1L, 2L))
      f <- expert_counts / (N * self$top_k)
      P <- routing_weights$mean(dim = 1L)
      self$aux_coef * self$num_experts * (f * P)$sum()
    } else {
      torch_tensor(0, requires_grad = FALSE, device = x$device)
    }

    # 3. 稠密计算 + 原地加权累加，避免稀疏 torch_nonzero() 触发 GPU-CPU 同步阻塞
    dense_weights <- torch_zeros_like(routing_weights)$scatter(
      dim = 2L, index = routing_indices, src = routing_weights_topk
    )$to(dtype = x$dtype)

    final_output <- torch_zeros_like(x_flat)
    for (i in seq_len(self$num_experts)) {
      weight_i <- dense_weights[, i]$unsqueeze(2L)
      expert_out <- self$experts[[i]](x_flat)
      final_output$add_(expert_out * weight_i)
    }
    final_output$add_(self$shared_expert(x_flat))

    list(output = final_output$view(c(B, S, D)), aux_loss = aux_loss)
  }
)

#' GQA + MoE Transformer Block
MoEBlock <- nn_module(
  "MoEBlock",
  initialize = function(dim, n_heads, max_seq_len = 1024L, n_kv_heads = NULL,
                        num_experts = 4L, top_k = 1L, aux_coef = 0.01,
                        dim_hidden_routed = NULL, multiple_of = 64L) {
    self$norm1 <- RMSNorm(dim)
    self$n_heads <- as.integer(n_heads)
    self$n_kv_heads <- if (is.null(n_kv_heads)) self$n_heads else as.integer(n_kv_heads)
    self$head_dim <- dim %/% self$n_heads

    self$q_proj   <- nn_linear(dim, self$n_heads * self$head_dim, bias = FALSE)
    self$k_proj   <- nn_linear(dim, self$n_kv_heads * self$head_dim, bias = FALSE)
    self$v_proj   <- nn_linear(dim, self$n_kv_heads * self$head_dim, bias = FALSE)
    self$out_proj <- nn_linear(dim, dim, bias = FALSE)

    self$rope <- RoPE(self$head_dim, max_seq_len)
    self$norm2 <- RMSNorm(dim)

    dim_hidden <- as.integer(multiple_of * ceiling((dim * 8 / 3) / multiple_of))
    self$moe <- MoELayer(
      dim = dim, dim_hidden = dim_hidden, num_experts = num_experts,
      top_k = top_k, aux_coef = aux_coef,
      dim_hidden_routed = dim_hidden_routed, multiple_of = multiple_of
    )
  },

  forward = function(x, past_kv = NULL) {
    B <- x$size(1); S <- x$size(2); D <- x$size(3)
    h_norm <- self$norm1(x)

    q <- self$q_proj(h_norm)$view(c(B, S, self$n_heads,    self$head_dim))$transpose(2, 3)$contiguous()
    k <- self$k_proj(h_norm)$view(c(B, S, self$n_kv_heads, self$head_dim))$transpose(2, 3)$contiguous()
    v <- self$v_proj(h_norm)$view(c(B, S, self$n_kv_heads, self$head_dim))$transpose(2, 3)$contiguous()

    seq_offset <- if (!is.null(past_kv)) past_kv$k$size(3) else 0L
    rope_out <- self$rope(q, k, offset = seq_offset)
    q <- rope_out$q; k <- rope_out$k

    if (!is.null(past_kv)) {
      k <- torch_cat(list(past_kv$k, k), dim = 3L)
      v <- torch_cat(list(past_kv$v, v), dim = 3L)
    }
    present_kv <- list(k = k, v = v)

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

    attn_out <- torch_scaled_dot_product_attention(
      query = q, key = k, value = v, attn_mask = NULL, is_causal = (S > 1L)
    )
    attn_out <- attn_out$to(dtype = orig_dtype)$transpose(2, 3)$reshape(c(B, S, D))

    x <- x + self$out_proj(attn_out)
    moe_res <- self$moe(self$norm2(x))
    list(hidden_states = x + moe_res$output, aux_loss = moe_res$aux_loss, present_kv = present_kv)
  }
)

#' 完整 MoE Causal LM
MoELM <- nn_module(
  "MoELM",
  initialize = function(vocab_size, dim, n_layers, n_heads, max_seq_len = 512L,
                        n_kv_heads = NULL, num_experts = 4L, top_k = 1L,
                        aux_coef = 0.01, dim_hidden_routed = NULL, multiple_of = 64L) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    self$layers <- nn_module_list(lapply(seq_len(n_layers), function(i) {
      MoEBlock(dim, n_heads, max_seq_len, n_kv_heads, num_experts,
                     top_k, aux_coef, dim_hidden_routed, multiple_of)
    }))
    self$norm_f <- RMSNorm(dim)

    self$apply(function(m) {
      if (inherits(m, c("nn_linear", "nn_embedding"))) {
        nn_init_normal_(m$weight, mean = 0, std = 0.02)
      }
    })
    res_std <- 0.02 / sqrt(2 * n_layers)
    for (i in seq_len(n_layers)) {
      nn_init_normal_(self$layers[[i]]$out_proj$weight, std = res_std)
      nn_init_normal_(self$layers[[i]]$moe$shared_expert$w3$weight, std = res_std)
      for (e in seq_len(num_experts)) {
        nn_init_normal_(self$layers[[i]]$moe$experts[[e]]$w3$weight, std = res_std)
      }
    }
  },

  forward = function(input_data, use_cache = FALSE, past_key_values = NULL) {
    x <- input_data$x
    y <- input_data$y
    loss_mask <- input_data$loss_mask
    device <- x$device

    h <- self$tok_emb(x)
    presents <- list()
    total_aux_loss <- torch_tensor(0, dtype = torch_float32(), device = device)

    for (i in seq_along(self$layers)) {
      layer_past <- if (!is.null(past_key_values)) past_key_values[[i]] else NULL
      out_i <- self$layers[[i]](h, past_kv = layer_past)
      h <- out_i$hidden_states
      total_aux_loss <- total_aux_loss + out_i$aux_loss
      if (use_cache) presents[[i]] <- out_i$present_kv
    }

    logits <- nnf_linear(self$norm_f(h), weight = self$tok_emb$weight)
    res <- list(logits = logits, aux_loss = total_aux_loss)
    if (use_cache) res$past_key_values <- presents

    if (!is.null(y)) {
      logits_flat <- logits$view(c(-1, logits$size(-1)))
      y_flat <- y$view(c(-1))
      if (!is.null(loss_mask)) {
        mask_flat <- loss_mask$view(c(-1))
        logits_flat <- logits_flat[mask_flat, ]
        y_flat <- y_flat[mask_flat]
      }
      ce_loss <- if (logits_flat$size(1) == 0L) {
        torch_tensor(0, requires_grad = self$training, device = device)
      } else {
        nnf_cross_entropy(logits_flat, y_flat)
      }
      res$ce_loss <- ce_loss
      res$loss <- ce_loss + total_aux_loss
    }
    res
  }
)

#' 诊断各层 MoE 路由负载分布并返回汇总表
diagnose_moe_balance <- function(model, x_sample) {
  was_training <- model$training
  model$eval()
  with_no_grad({
    model(list(x = x_sample, y = NULL, loss_mask = NULL))
  })
  if (was_training) model$train()

  rows <- lapply(seq_along(model$layers), function(l_idx) {
    moe <- model$layers[[l_idx]]$moe
    ri <- as.integer(moe$last_routing_indices$to(device = "cpu"))
    E <- moe$num_experts
    counts <- tabulate(ri, nbins = E)
    pcts <- counts / sum(counts) * 100
    ideal <- 100 / E
    max_dev <- max(abs(pcts - ideal))
    status <- if (max_dev > 30) "COLLAPSE" else if (max_dev > 15) "SKEWED" else "OK"

    df <- data.frame(
      layer = l_idx,
      expert = seq_len(E),
      pct = round(pcts, 1),
      status = status
    )
    df
  })
  do.call(rbind, rows)
}

# =====================================================================
# JEPA 世界模型模块（Context/Target 双网络 + VQ Codebook + VICReg + CE 锚定）
# 原仓库对应：stat-llm-lab/world_model/jepa_model.R, 01_pretrain.R
# =====================================================================

library(torch)
source("R/atomic_blocks.R")

#' 向量量化码本模块（余弦点积寻址 + Straight-Through 梯度直通）
VQLayer <- nn_module(
  "VQLayer",
  initialize = function() {},
  forward = function(states, codebook_weight) {
    orig_shape <- states$size()
    flat <- states$reshape(c(-1L, orig_shape[3]))

    pred_norm <- nnf_normalize(flat, p = 2, dim = -1L)
    cb_norm   <- nnf_normalize(codebook_weight, p = 2, dim = -1L)

    sim <- torch_matmul(pred_norm, cb_norm$t())
    indices <- torch_argmax(sim, dim = -1L)

    quantized <- nnf_embedding(indices, codebook_weight)$reshape(orig_shape)
    # Straight-Through Estimator (STE)：前向取离散码本，反向直通给连续隐状态
    quantized_ste <- states + (quantized - states)$detach()

    list(quantized = quantized_ste, indices = indices)
  }
)

#' JEPA_VQ：支持完整 5 项损失与消融开关的 JEPA 世界模型
JEPA_VQ <- nn_module(
  "JEPA_VQ",
  initialize = function(vocab_size, dim, n_layers, n_heads, max_seq_len = 512L,
                        num_clusters = 4096L, use_vicreg = TRUE, ce_coef = 0.2) {
    self$use_vicreg <- use_vicreg
    self$ce_coef <- ce_coef

    self$tok_emb <- nn_embedding(vocab_size, dim)
    nn_init_normal_(self$tok_emb$weight, mean = 0, std = 0.02)

    # VQ 概念码本：num_clusters x dim
    self$codebook_weight <- nn_parameter(torch_randn(num_clusters, dim))
    nn_init_normal_(self$codebook_weight, mean = 0, std = 1 / sqrt(dim))

    # Context 在线编码器
    self$layers <- nn_module_list(lapply(
      seq_len(n_layers), function(i) TransformerBlock(dim, n_heads, max_seq_len)
    ))
    self$norm_f <- RMSNorm(dim)

    # Target 目标编码器（冻结梯度，由 EMA 平滑同步更新）
    self$target_layers <- nn_module_list(lapply(
      seq_len(n_layers), function(i) TransformerBlock(dim, n_heads, max_seq_len)
    ))
    for (p in self$target_layers$parameters) p$requires_grad_(FALSE)
    self$target_norm_f <- RMSNorm(dim)
    for (p in self$target_norm_f$parameters) p$requires_grad_(FALSE)

    # 继承 LRP 的残差增量预测器（末层零初始化）
    self$predictor <- nn_sequential(
      nn_linear(dim, dim),
      nn_silu(),
      nn_linear(dim, dim)
    )
    nn_init_zeros_(self$predictor[[3]]$weight)
    if (!is.null(self$predictor[[3]]$bias)) nn_init_zeros_(self$predictor[[3]]$bias)

    self$vq_layer <- VQLayer()
  },

  forward = function(input_data) {
    x <- input_data$x
    y <- input_data$y

    # Context 路径
    h_x <- self$tok_emb(x)
    for (i in seq_along(self$layers)) h_x <- self$layers[[i]](h_x)
    h_x <- self$norm_f(h_x)
    pred_z <- h_x + self$predictor(h_x)

    res <- list(pred = pred_z)
    if (is.null(y)) return(res)

    # Target 路径（无梯度） + VQ 离散投影
    with_no_grad({
      h_y <- self$tok_emb(y)
      for (i in seq_along(self$target_layers)) h_y <- self$target_layers[[i]](h_y)
      h_y <- self$target_norm_f(h_y)
    })
    vq_out <- self$vq_layer(h_y, self$codebook_weight)
    target_q <- vq_out$quantized

    # 1. 潜空间预测 MSE + 2. VQ 承诺损失
    pred_loss <- nnf_mse_loss(pred_z, target_q$detach())
    quantized_centroids <- self$codebook_weight[vq_out$indices]$view(h_y$size())
    commit_loss <- 0.25 * nnf_mse_loss(quantized_centroids, h_y$detach())

    # 3 & 4. VICReg 方差与协方差正则（提前除 sqrt(N-1) 防止 FP16 溢出）
    pred_flat <- pred_z$reshape(c(-1L, pred_z$size(3)))$to(dtype = torch_float32())
    n_tok <- pred_flat$size(1)
    std_z <- torch_sqrt(torch_var(pred_flat, dim = 1L, unbiased = FALSE) + 1e-4)
    mean_std <- as.numeric(std_z$mean()$item())
    var_loss <- torch_mean(nnf_relu(1.0 - std_z))

    z_centered <- pred_flat - pred_flat$mean(dim = 1L, keepdim = TRUE)
    z_scaled <- z_centered / sqrt(max(1, n_tok - 1))
    cov_z <- torch_matmul(z_scaled$t(), z_scaled)
    cov_off <- cov_z - torch_diag(torch_diag(cov_z))
    cov_loss <- torch_sum(cov_off$pow(2)) / cov_z$size(1)

    vicreg_loss <- if (self$use_vicreg) 1.0 * var_loss + 0.04 * cov_loss else torch_tensor(0, device = x$device)

    # 5. 真理之锚：20% CE 词表对齐损失
    logits_anchor <- torch_matmul(pred_z, self$tok_emb$weight$t())
    ce_loss <- nnf_cross_entropy(logits_anchor$view(c(-1L, logits_anchor$size(-1L))), y$view(-1L))
    ce_term <- if (self$ce_coef > 0) self$ce_coef * ce_loss else torch_tensor(0, device = x$device)

    res$loss <- pred_loss + commit_loss + vicreg_loss + ce_term
    res$pred_loss <- pred_loss
    res$commit_loss <- commit_loss
    res$var_loss <- var_loss
    res$cov_loss <- cov_loss
    res$ce_loss <- ce_loss
    res$mean_std <- mean_std
    res$n_active_codes <- length(unique(as.integer(vq_out$indices$to(device = "cpu"))))
    res
  }
)

#' 训练启动前强制对齐 Context 与 Target 权重
jepa_ema_sync <- function(model) {
  with_no_grad({
    for (i in seq_along(model$target_layers$parameters)) {
      model$target_layers$parameters[[i]]$copy_(model$layers$parameters[[i]])
    }
    model$target_norm_f$weight$copy_(model$norm_f$weight)
  })
}

#' 每步迭代后执行指数移动平均更新：theta_target <- tau * theta_target + (1 - tau) * theta_online
jepa_ema_update <- function(model, tau = 0.99) {
  with_no_grad({
    for (i in seq_along(model$target_layers$parameters)) {
      model$target_layers$parameters[[i]]$mul_(tau)$add_(model$layers$parameters[[i]] * (1 - tau))
    }
    model$target_norm_f$weight$mul_(tau)$add_(model$norm_f$weight * (1 - tau))
  })
}

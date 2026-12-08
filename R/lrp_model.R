# =====================================================================
# 潜在空间残差预测模型（Latent Residual Predictor, LRP）
# 原仓库对应：stat-llm-lab/latent_residual/LRP_model.R, 03_sft_train.R
# =====================================================================

library(torch)
source("R/atomic_blocks.R")

LRPModel <- nn_module(
  "LRPModel",
  initialize = function(vocab_size, dim, n_layers, n_heads, max_seq_len = 512L) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    nn_init_normal_(self$tok_emb$weight, mean = 0, std = 0.02)

    self$layers <- nn_module_list(lapply(
      seq_len(n_layers),
      function(i) TransformerBlock(dim, n_heads, max_seq_len)
    ))
    self$norm_f <- RMSNorm(dim)

    # 2 层非线性残差预测器：显式预测下一词元的语义增量 delta_h
    self$predictor <- nn_sequential(
      nn_linear(dim, dim),
      nn_silu(),
      nn_linear(dim, dim)
    )

    # 主干采用与 CausalLM / GQALM 一致的 N(0, 0.02) 与残差输出缩放初始化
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

    # 末层零初始化：使模型在第 0 步退化为与标准 Causal LM 完全等价的恒等映射
    nn_init_zeros_(self$predictor[[3]]$weight)
    if (!is.null(self$predictor[[3]]$bias)) {
      nn_init_zeros_(self$predictor[[3]]$bias)
    }
  },

  forward = function(input_data) {
    x <- input_data$x
    y <- input_data$y
    loss_mask <- input_data$loss_mask
    device <- x$device

    h <- self$tok_emb(x)
    for (i in seq_along(self$layers)) {
      h <- self$layers[[i]](h)
    }

    h_norm <- self$norm_f(h)
    semantic_delta <- self$predictor(h_norm)
    pred <- h_norm + semantic_delta

    res <- list(pred = pred, h = h_norm, delta_h = semantic_delta)

    if (!is.null(y)) {
      logits <- torch_matmul(pred, self$tok_emb$weight$t())
      logits_flat <- logits$view(c(-1, self$tok_emb$weight$size(1)))
      y_flat <- y$view(c(-1))

      if (!is.null(loss_mask)) {
        mask_flat <- loss_mask$view(c(-1))
        raw_loss <- nnf_cross_entropy(logits_flat, y_flat, reduction = "none")
        denom <- mask_flat$sum()
        res$loss <- if (as.integer(denom$item()) == 0L) {
          torch_tensor(0, requires_grad = self$training, device = device)
        } else {
          (raw_loss * mask_flat)$sum() / denom
        }
      } else {
        res$loss <- nnf_cross_entropy(logits_flat, y_flat)
      }
      res$logits <- logits
    }

    res
  }
)

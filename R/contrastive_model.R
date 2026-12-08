# =====================================================================
# Token 级潜语义对比学习模型（Per-Position InfoNCE + CE 辅助安全网）
# 原仓库对应：stat-llm-lab/latent_contrastive/contrastive_model.R,
#            pure_infonce/contrastive_model.R, 01_pretrain.R
# =====================================================================

library(torch)
source("R/atomic_blocks.R")

TokenLatentModel <- nn_module(
  "TokenLatentModel",
  initialize = function(vocab_size, dim, n_layers, n_heads, max_seq_len = 512L,
                        temperature = 0.2, ce_weight = 0.5, mask_false_neg = TRUE) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    self$layers <- nn_module_list(lapply(
      seq_len(n_layers),
      function(i) TransformerBlock(dim, n_heads, max_seq_len)
    ))
    self$norm_f <- RMSNorm(dim)

    # 3 层非线性 Predictor：拉开隐藏表征 h 与对比匹配空间的投影结构
    self$predictor <- nn_sequential(
      nn_linear(dim, dim * 2L),
      RMSNorm(dim * 2L),
      nn_silu(),
      nn_linear(dim * 2L, dim),
      RMSNorm(dim),
      nn_silu(),
      nn_linear(dim, dim)
    )

    self$temperature <- nn_buffer(torch_tensor(temperature))
    self$ce_weight <- nn_buffer(torch_tensor(ce_weight))
    self$mask_false_neg <- mask_false_neg
  },

  encode = function(x_tokens) {
    h <- self$tok_emb(x_tokens)
    for (i in seq_along(self$layers)) h <- self$layers[[i]](h)
    self$norm_f(h)
  },

  #' 双推理路径之一：传统线性词表投影
  ce_logits = function(h) {
    torch_matmul(h, self$tok_emb$weight$transpose(1L, 2L))
  },

  #' 双推理路径之二：L2 归一化潜空间余弦相似度匹配
  cosine_logits = function(h) {
    pred <- self$predictor(h)
    pred_norm <- nnf_normalize(pred, p = 2, dim = -1L)
    emb_norm  <- nnf_normalize(self$tok_emb$weight, p = 2, dim = -1L)
    torch_matmul(pred_norm, emb_norm$transpose(1L, 2L)) / self$temperature
  },

  forward = function(input_data, detach_target = TRUE, cur_ce_weight = NULL) {
    x_tokens <- input_data$x
    y_tokens <- input_data$y
    B <- x_tokens$size(1); S <- x_tokens$size(2)
    device <- x_tokens$device

    h <- self$encode(x_tokens)          # [B, S, D]
    pred <- self$predictor(h)           # [B, S, D]

    target_emb <- self$tok_emb(y_tokens)
    if (detach_target) target_emb <- target_emb$detach()

    pred_norm   <- nnf_normalize(pred, p = 2, dim = -1L)
    target_norm <- nnf_normalize(target_emb, p = 2, dim = -1L)

    # 转为 [S, B, D]：在每个位置独立执行 Batch 内 B x B 对比，防止 [B*S, B*S] 显存爆炸
    pred_t   <- pred_norm$transpose(1L, 2L)
    target_t <- target_norm$transpose(1L, 2L)
    sim <- torch_bmm(pred_t, target_t$transpose(2L, 3L)) / self$temperature # [S, B, B]

    # 假阴性掩码：若同位置不同样本的目标词恰好相同，填入 -100 避免互相推远
    if (self$mask_false_neg && B > 1L) {
      y_t <- y_tokens$transpose(1L, 2L) # [S, B]
      same_tok <- (y_t$unsqueeze(3L) == y_t$unsqueeze(2L))
      diag_mask <- torch_eye(B, dtype = torch_bool(), device = device)$
        unsqueeze(1L)$expand(c(S, B, B))
      sim$masked_fill_(same_tok & (!diag_mask), -100.0)
    }

    labels <- torch_arange(1L, B, dtype = torch_long(), device = device)$
      unsqueeze(1L)$expand(c(S, B))
    contrastive_loss <- nnf_cross_entropy(sim$reshape(c(S * B, B)), labels$reshape(c(S * B)))

    ce_logits <- self$ce_logits(h)
    ce_loss <- nnf_cross_entropy(ce_logits$reshape(c(B * S, -1L)), y_tokens$reshape(c(B * S)))

    w_ce <- if (is.null(cur_ce_weight)) self$ce_weight else cur_ce_weight
    total_loss <- contrastive_loss + w_ce * ce_loss

    list(
      loss = total_loss,
      contrastive = contrastive_loss,
      ce = ce_loss,
      sim_sample = sim[1, , ]$detach()
    )
  }
)

#' CE 辅助损失余弦退火调度：从 start 过渡到 end，逐步让位于潜空间对比目标
ce_weight_cosine <- function(step, total_steps, start = 0.5, end = 0.05) {
  progress <- min(1.0, max(0.0, step / max(1, total_steps)))
  end + (start - end) * 0.5 * (1 + cos(pi * progress))
}

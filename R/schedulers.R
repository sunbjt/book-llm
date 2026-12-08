# =====================================================================
# 学习率调度与分组优化器模块（WSD + Grouped AdamW）
# 原仓库对应：stat-llm-lab/causal_lm/01_pretrain.R, img/wsd_multiplier.R
# =====================================================================

library(torch)

#' WSD (Warmup - Stable - Decay) 三阶段学习率乘子
#'
#' @param step 当前步数（torch lr_lambda 从 0 开始传入）
#' @param total_steps 总优化步数
#' @param warmup_pct 线性预热占比
#' @param decay_pct 余弦退火占比
#' @param min_mult 退火末期保底乘子，避免学习率归零停滞
wsd_multiplier <- function(step, total_steps,
                           warmup_pct = 0.1, decay_pct = 0.2, min_mult = 0.1) {
  current_step <- as.numeric(step) + 1
  total_steps <- max(1, as.numeric(total_steps))

  warmup_steps <- total_steps * warmup_pct
  decay_steps <- total_steps * decay_pct
  stable_steps <- max(0, total_steps - warmup_steps - decay_steps)

  if (warmup_steps > 0 && current_step <= warmup_steps) {
    return(current_step / warmup_steps)
  }
  if (current_step <= warmup_steps + stable_steps) {
    return(1.0)
  }
  if (decay_steps <= 0) {
    return(1.0)
  }

  decay_step <- current_step - (warmup_steps + stable_steps)
  progress <- min(1.0, max(0.0, decay_step / decay_steps))
  cosine_decay <- 0.5 * (1 + cos(pi * progress))
  max(min_mult, cosine_decay)
}

#' 分组优化器：对词嵌入层施加较温和的学习率，避免稀疏更新震荡
custom_grouped_optim <- function(params, lr = 3e-4, emb_lr = 1e-4,
                                 weight_decay = 0.05, ...) {
  emb_names <- grep("^tok_emb|^pos_emb|^lm_head", names(params), value = TRUE)
  other_names <- setdiff(names(params), emb_names)

  grouped_params <- list()
  if (length(emb_names) > 0L) {
    grouped_params[[length(grouped_params) + 1L]] <- list(params = params[emb_names], lr = emb_lr)
  }
  if (length(other_names) > 0L) {
    grouped_params[[length(grouped_params) + 1L]] <- list(params = params[other_names], lr = lr)
  }

  optim_adamw(grouped_params, weight_decay = weight_decay, ...)
}

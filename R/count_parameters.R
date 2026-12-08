# =====================================================================
# 模型参数量统计与分组件解剖工具
# 原仓库对应：stat-llm-lab/utils/count_parameters.R
# =====================================================================

library(torch)

#' 统计模型总参数量与可训练参数量
#'
#' @param model torch nn_module 实例
#' @param verbose 是否打印汇总
#' @return 包含 total、trainable 与 by_component 明细的列表
count_parameters <- function(model, verbose = TRUE) {
  params <- model$parameters
  total_params <- sum(vapply(params, function(p) p$numel(), numeric(1)))
  trainable_params <- sum(vapply(params, function(p) {
    if (p$requires_grad) p$numel() else 0
  }, numeric(1)))

  if (verbose) {
    cat(sprintf("总参数量:   %s (%.2f M)\n",
                format(total_params, big.mark = ","), total_params / 1e6))
    cat(sprintf("可训练参数: %s (%.2f M)\n",
                format(trainable_params, big.mark = ","), trainable_params / 1e6))
  }

  invisible(list(
    total = total_params,
    trainable = trainable_params,
    total_m = total_params / 1e6
  ))
}

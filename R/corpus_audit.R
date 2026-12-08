# =====================================================================
# 语料完备度审计（PMI）与词级错误诊断（Loss Probe）模块
# 原仓库对应：stat-llm-lab/token_quality/loss_probe.R 与 readme.md 第四章
# =====================================================================

library(data.table)
library(torch)

#' 基于 BPE Token ID 序列计算相邻二元词对的 PMI（点互信息）
#'
#' @param id_list 由整数向量组成的列表（每篇文档对应一个向量）
#' @param decode_fn 将单个或批量 token ID 解码为可读字符的函数
#' @param ignore_ids 需要排除的特殊词元 ID（如 PAD/UNK/BOS/EOS）
#' @param min_cooccur 最小共现次数门槛，避免偶发孤立噪音主导榜单
compute_bigram_pmi <- function(id_list, decode_fn,
                               ignore_ids = 1:4, min_cooccur = 2L) {
  # 构建相邻 bigram 表（严禁跨文档拼接边界）
  pair_list <- lapply(id_list, function(ids) {
    if (length(ids) < 2L) return(NULL)
    data.table(x = ids[-length(ids)], y = ids[-1L])
  })
  pairs <- rbindlist(pair_list)
  pairs <- pairs[!(x %in% ignore_ids) & !(y %in% ignore_ids)]

  all_tokens <- unlist(id_list, use.names = FALSE)
  all_tokens <- all_tokens[!(all_tokens %in% ignore_ids)]
  n_total <- as.numeric(length(all_tokens))

  freq_uni <- data.table(id = all_tokens)[, .(N = .N), by = id]
  freq_bi  <- pairs[, .(Nxy = .N), by = .(x, y)][Nxy >= min_cooccur]

  if (nrow(freq_bi) == 0L) {
    return(data.table(
      x = integer(), y = integer(), entity = character(),
      Nx = integer(), Ny = integer(), Nxy = integer(), pmi = numeric()
    ))
  }

  # 关联左右词元各自边缘频次 Nx, Ny
  res <- merge(freq_bi, freq_uni[, .(x = id, Nx = N)], by = "x", all.x = TRUE)
  res <- merge(res,     freq_uni[, .(y = id, Ny = N)], by = "y", all.x = TRUE)

  # PMI = log2( (Nxy / N_total) / ((Nx / N_total) * (Ny / N_total)) )
  res[, pmi := log2((as.numeric(Nxy) * n_total) / (as.numeric(Nx) * as.numeric(Ny)))]

  # 仅对保留下来的候选 ID 做一次向量化解码并合并成可读实体
  res[, tok_x := vapply(x, function(id) decode_fn(id), character(1))]
  res[, tok_y := vapply(y, function(id) decode_fn(id), character(1))]
  res[, entity := paste0(tok_x, tok_y)]

  # 过滤空白词元与纯标点组合
  res <- res[nzchar(trimws(tok_x)) & nzchar(trimws(tok_y))]
  res <- res[!grepl("^[[:punct:]\\s]+$", tok_x) & !grepl("^[[:punct:]\\s]+$", tok_y)]
  res[order(-pmi, -Nxy)]
}

#' 词级错误分析探针：关闭 reduction 计算每个目标 Token 的预测交叉熵
#'
#' @param logits_fn 接收输入张量 x [B, S] 返回词表 logits [B, S, V] 的前向函数
#' @param x_tensor 输入序列 [N, S]
#' @param y_tensor 目标序列 [N, S]
#' @param decode_fn token ID 解码函数
#' @param ignore_ids 忽略统计的特殊词元（如 PAD/BOS/EOS）
probe_token_losses <- function(logits_fn, x_tensor, y_tensor, decode_fn,
                               ignore_ids = c(1L, 3L, 4L)) {
  with_no_grad({
    logits <- logits_fn(x_tensor)
    vocab_size <- logits$size(-1)
    logits_flat <- logits$view(c(-1, vocab_size))
    y_flat <- y_tensor$view(c(-1))

    raw_loss <- nnf_cross_entropy(logits_flat, y_flat, reduction = "none")

    dt <- data.table(
      token_id = as.integer(y_flat$to(device = "cpu")),
      loss_val = as.numeric(raw_loss$to(device = "cpu"))
    )
  })

  dt <- dt[!(token_id %in% ignore_ids)]
  profile <- dt[, .(
    avg_loss = mean(loss_val),
    loss_sd  = if (.N > 1L) sd(loss_val) else 0,
    freq     = .N
  ), by = token_id]

  profile[, token := vapply(token_id, function(id) decode_fn(id), character(1))]
  profile[order(-avg_loss, -freq)]
}

# =====================================================================
# 跨词表软标签知识蒸馏核心模块
# 原仓库对应：stat-llm-lab/Distillation/02_train.R & 01b_student_project.py
# =====================================================================

library(torch)

#' 构造 Coverage 加权的软硬联合蒸馏损失函数
#'
#' @param alpha 硬标签 Cross-Entropy 权重（原仓库 02_train.R 设为 0.4，即 0.6*KL + 0.4*CE）
#' @param temp 蒸馏温度 T，反向按 T^2 缩放梯度
distill_loss_fn <- function(alpha = 0.4, temp = 1.0) {
  function(student_logits, target) {
    dev <- student_logits$device
    vocab_size <- student_logits$size(3L)

    y_hard       <- target$y_hard$to(device = dev)
    t_topk_ids   <- target$topk_ids$to(device = dev)
    t_topk_probs <- target$topk_probs$to(device = dev)
    loss_mask    <- target$loss_mask$to(device = dev)

    # 1. 越界与 PAD 保护（R 1-based 索引，<=0 或 >V 置为安全索引 1 并清零概率）
    invalid_mask    <- (t_topk_ids <= 0L) | (t_topk_ids > vocab_size)
    safe_topk_ids   <- torch_where(invalid_mask, torch_tensor(1L, device = dev, dtype = torch_long()), t_topk_ids)
    safe_topk_probs <- torch_where(invalid_mask, torch_tensor(0.0, device = dev), t_topk_probs)

    # 2. Coverage M：截断 Top-K 并剔除跨词表不可映射碎片后，教师分布残留的总概率质量
    M <- safe_topk_probs$sum(dim = 3L, keepdim = TRUE) # [B, S, 1]
    q_T <- safe_topk_probs / (M + 1e-8)                # [B, S, K] 条件归一化分布

    # 3. 提取学生对应 Top-K 词元的温度缩放对数概率
    student_log_probs      <- nnf_log_softmax(student_logits / temp, dim = 3L)
    student_topk_log_probs <- torch_gather(student_log_probs, dim = 3L, index = safe_topk_ids)

    # 4. 计算标准 KL(q_T || p_S) 并乘以 Coverage M 加权，防止低覆盖位置梯度的虚高放大
    loss_mask_float <- loss_mask$to(dtype = torch_float32())
    valid_kl_mask   <- (M$squeeze(3L) > 0.0)$to(dtype = torch_float32()) * loss_mask_float

    q_T_clamped <- torch_clamp(q_T, min = 1e-8, max = 1.0)
    q_T_log     <- torch_log(q_T_clamped)
    kl_raw      <- torch_sum(q_T * (q_T_log - student_topk_log_probs), dim = 3L) # [B, S]
    token_kd    <- M$squeeze(3L) * kl_raw

    num_valid_kl <- valid_kl_mask$sum()$clamp(min = 1.0)
    kd_loss      <- (token_kd * valid_kl_mask)$sum() / num_valid_kl

    # 5. 硬标签交叉熵损失（带 ignore_index = -100L）
    logits_flat   <- student_logits$view(c(-1L, vocab_size))
    y_flat        <- y_hard$view(-1L)
    mask_flat     <- loss_mask$view(-1L)
    y_flat_masked <- torch_where(
      mask_flat, y_flat, torch_tensor(-100L, device = dev, dtype = torch_long())
    )
    ce_loss <- nnf_cross_entropy(logits_flat, y_flat_masked, ignore_index = -100L)

    total <- (1.0 - alpha) * (temp^2) * kd_loss + alpha * ce_loss
    mean_cov <- (M$squeeze(3L) * valid_kl_mask)$sum() / num_valid_kl
    list(total = total, kl = kd_loss, ce = ce_loss, mean_coverage = mean_cov)
  }
}

#' 字符级偏移辅助：计算子词切片在干净文本中的 [start, end) 半开字符区间
compute_subword_spans <- function(subwords, clean_txt) {
  parts <- gsub("\u2581", " ", subwords, fixed = TRUE)
  if (length(parts) > 0 && startsWith(parts[1], " ") && !startsWith(clean_txt, " ")) {
    parts[1] <- substring(parts[1], 2L)
  }
  lens <- nchar(parts, type = "chars")
  ends <- cumsum(lens)
  starts <- c(0L, head(ends, -1L))
  list(parts = parts, starts = starts, ends = ends)
}

#' 从字符偏移 b 定位对应的子词下标（对应 01b_student_project.py 中 subword_at）
find_span_at_char <- function(starts, ends, b) {
  idx <- which(starts <= b & b < ends)
  if (length(idx) == 0L) return(NA_integer_)
  idx[1L]
}

#' 基于共同字符坐标尺查找学生目标起始偏移 b 对应的教师预测步 j 与词内偏移 off
#' 对应 01b_student_project.py 中 find_teacher_signal(b, t_starts, t_ends)
#'
#' @param b 学生下一目标词元在干净文本中的 0-based 起始字符偏移
#' @param t_starts 教师各词元的 0-based 起始字符偏移向量
#' @param t_ends 教师各词元的 0-based 结束字符偏移向量（半开区间）
find_teacher_signal <- function(b, t_starts, t_ends) {
  k <- find_span_at_char(t_starts, t_ends, b)
  if (is.na(k)) return(NULL)
  # 教师第 k 个词元由第 k-1 步预测产生；若 k == 1（首词元），教师尚无前序预测，直接跳过
  j <- k - 1L
  if (j < 1L) return(NULL)
  list(teacher_step = j, inner_offset = b - t_starts[k], teacher_tok_idx = k)
}

#' 演示将一组带字符偏移的教师候选词按学生分词器映射并聚合概率
#'
#' @param candidate_texts 教师 Top-K 解码得到的文本片段向量
#' @param candidate_probs 对应教师概率向量
#' @param char_offset 学生下一目标词首字符在当前教师 token 内部的偏移量（0-based）
#' @param student_tokenizer BPETokenizer 实例
#' @param top_k 截断保留长度
#' @param junk_ids 需要过滤的特殊符号 ID 集合
project_teacher_topk_toy <- function(candidate_texts, candidate_probs,
                                     char_offset, student_tokenizer,
                                     top_k = 16L,
                                     junk_ids = c(1L, 2L, 3L, 4L)) {
  agg <- list()
  for (k in seq_along(candidate_texts)) {
    txt <- candidate_texts[k]
    p   <- candidate_probs[k]
    if (!nzchar(txt) || p <= 0) next

    enc  <- tokenizers.bpe::bpe_encode(student_tokenizer$model, x = txt, type = "subwords")[[1]]
    ids0 <- tokenizers.bpe::bpe_encode(student_tokenizer$model, x = txt, type = "ids")[[1]]
    if (length(ids0) == 0L) next

    spans <- compute_subword_spans(enc, txt)
    idx <- find_span_at_char(spans$starts, spans$ends, char_offset)
    if (is.na(idx)) next

    sid <- as.integer(ids0[idx]) + 1L
    if (sid %in% junk_ids) next

    key <- as.character(sid)
    agg[[key]] <- (agg[[key]] %||% 0.0) + p
  }

  out_ids   <- rep(1L, top_k)
  out_probs <- rep(0.0, top_k)
  if (length(agg) > 0L) {
    vals <- unlist(agg, use.names = TRUE)
    ord  <- order(vals, decreasing = TRUE)
    n_keep <- min(length(ord), top_k)
    out_ids[seq_len(n_keep)]   <- as.integer(names(vals)[ord[seq_len(n_keep)]])
    out_probs[seq_len(n_keep)] <- as.numeric(vals[ord[seq_len(n_keep)]])
  }
  list(ids = out_ids, probs = out_probs, coverage = sum(out_probs))
}

#' 端到端单句跨词表投影（对应 01b_student_project.py 中 build_sample）
#' 直接展示“一句原话在教师切分与学生切分完全不同时，如何生成最终训练张量行”
#'
#' @param teacher_tokens 教师分词后的字符向量（如 c("我", "非常", "喜欢", "苹果汁")）
#' @param teacher_topk_list 长度为 length(teacher_tokens)-1 的列表，第 j 项为 list(tokens=..., probs=...)
#' @param student_tokens 学生分词后的字符向量（如 c("我", "非", "常", "喜欢", "苹果", "汁")）
#' @param reencode_fn 给定候选文本并返回学生切分字符向量的函数（实际场景为学生 BPE）
build_student_sample_toy <- function(teacher_tokens, teacher_topk_list,
                                     student_tokens, reencode_fn) {
  t_ends   <- cumsum(nchar(teacher_tokens, type = "chars"))
  t_starts <- c(0L, head(t_ends, -1L))

  s_ends   <- cumsum(nchar(student_tokens, type = "chars"))
  s_starts <- c(0L, head(s_ends, -1L))

  n_steps <- length(student_tokens) - 1L
  rows <- lapply(seq_len(n_steps), function(i) {
    x_tok <- student_tokens[i]
    y_tok <- student_tokens[i + 1L]
    b     <- s_starts[i + 1L]

    sig <- find_teacher_signal(b, t_starts, t_ends)
    if (is.null(sig) || sig$teacher_step > length(teacher_topk_list)) {
      return(data.frame(
        step_i = i, x = x_tok, y_hard = y_tok, char_b = b,
        teacher_j = NA_integer_, inner_off = NA_integer_,
        aligned_topk = "(无前序教师预测 -> 跳过)", coverage_M = 0.0, loss_mask = FALSE
      ))
    }

    j   <- sig$teacher_step
    off <- sig$inner_offset
    cand <- teacher_topk_list[[j]]

    agg <- list()
    for (m in seq_along(cand$tokens)) {
      sub_parts <- reencode_fn(cand$tokens[m])
      c_ends    <- cumsum(nchar(sub_parts, type = "chars"))
      c_starts  <- c(0L, head(c_ends, -1L))
      hit_idx   <- find_span_at_char(c_starts, c_ends, off)
      if (is.na(hit_idx)) next
      stu_piece <- sub_parts[hit_idx]
      agg[[stu_piece]] <- (agg[[stu_piece]] %||% 0.0) + cand$probs[m]
    }

    vals <- unlist(agg, use.names = TRUE)
    if (length(vals) == 0L) {
      top_str <- "(候选均越界)"
      cov_m <- 0.0
    } else {
      ord <- order(vals, decreasing = TRUE)
      vals <- vals[ord]
      top_str <- paste(sprintf("%s:%.2f", names(vals), vals), collapse = ", ")
      cov_m <- sum(vals)
    }

    data.frame(
      step_i = i, x = x_tok, y_hard = y_tok, char_b = b,
      teacher_j = j, inner_off = off,
      aligned_topk = top_str, coverage_M = round(cov_m, 2), loss_mask = TRUE
    )
  })
  do.call(rbind, rows)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

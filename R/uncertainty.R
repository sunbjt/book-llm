# =====================================================================
# 不确定性量化、共形校准与自验证幻觉拦截模块
# 原仓库对应：labs/07_conformal_inference.R, 10_semantic_entropy.R, 06_self_verifier.R
# =====================================================================

library(torch)

#' 1. 启发式 Top-p (Nucleus) 不确定性监控（基于原始未扰动 Logits）
#' 对应 07_conformal_inference.R：仅反映分布平坦度，无有限样本覆盖率保证
sample_top_p_uncertainty <- function(logits_raw, alpha = 0.1) {
  probs <- nnf_softmax(logits_raw, dim = -1L)
  sort_res <- torch_sort(probs, descending = TRUE)
  sorted_probs <- sort_res[[1]]
  sorted_idx   <- sort_res[[2]]

  cumsum_probs <- torch_cumsum(sorted_probs, dim = -1L)
  mask <- cumsum_probs > (1.0 - alpha)
  cutoff_idx <- if (mask$any()$item()) {
    as.integer(mask$nonzero()[1, 1]$item())
  } else {
    sorted_probs$size(1L)
  }

  cp_indices <- as.integer(as.array(sorted_idx[1:cutoff_idx]$to(device = "cpu")))
  cp_probs   <- sorted_probs[1:cutoff_idx]
  renorm     <- cp_probs / cp_probs$sum()
  pick_pos   <- as.integer(torch_multinomial(renorm, num_samples = 1L)$item())
  vocab_size <- sorted_probs$size(1L)

  list(
    next_token_id = cp_indices[pick_pos],
    candidate_set = cp_indices,
    set_size      = cutoff_idx,
    set_size_pct  = cutoff_idx / vocab_size * 100
  )
}

#' 2A. 严格 Split Conformal Prediction 校准步：在独立校准集上计算非一致性分位数 q_hat
#' 非一致性分数 s_i = 1 - P(y_true | x_i)
#'
#' @param cal_probs 矩阵或张量 [N_cal, V]，行和为 1
#' @param cal_targets 整数向量（1-based 真实下一词元索引），长度 N_cal
#' @param alpha 目标错误率容忍上限（覆盖保证 >= 1 - alpha）
split_conformal_calibrate <- function(cal_probs, cal_targets, alpha = 0.1) {
  probs_mat <- if (inherits(cal_probs, "torch_tensor")) {
    as.matrix(cal_probs$to(device = "cpu"))
  } else {
    as.matrix(cal_probs)
  }
  n_cal <- length(cal_targets)
  true_probs <- probs_mat[cbind(seq_len(n_cal), as.integer(cal_targets))]
  scores <- 1.0 - true_probs

  # 有限样本修正分位点 ceil((n + 1) * (1 - alpha)) / n
  q_level <- min(1.0, ceiling((n_cal + 1L) * (1.0 - alpha)) / n_cal)
  q_hat <- as.numeric(stats::quantile(scores, probs = q_level, type = 1))
  list(q_hat = q_hat, cal_scores = scores, n_cal = n_cal, q_level = q_level)
}

#' 2B. 共形预测集合构造：保留所有满足 1 - P(v | x) <= q_hat 的词元
predict_conformal_set <- function(probs_row, q_hat) {
  p_vec <- if (inherits(probs_row, "torch_tensor")) {
    as.numeric(probs_row$to(device = "cpu"))
  } else {
    as.numeric(probs_row)
  }
  idx <- which((1.0 - p_vec) <= q_hat)
  if (length(idx) == 0L) {
    idx <- which.max(p_vec)
  }
  idx[order(p_vec[idx], decreasing = TRUE)]
}

#' 3. 语义等效聚类与香农语义熵计算（对应 10_semantic_entropy.R）
default_semantic_equiv <- function(t1, t2) {
  c1 <- gsub("[[:punct:][:space:]]", "", t1)
  c2 <- gsub("[[:punct:][:space:]]", "", t2)
  c1 == c2
}

compute_semantic_entropy <- function(responses, equiv_fn = default_semantic_equiv) {
  n <- length(responses)
  if (n == 0L) return(list(entropy = 0.0, clusters = list(), probs = numeric(0)))

  clusters <- list()
  for (res in responses) {
    matched <- FALSE
    for (i in seq_along(clusters)) {
      if (equiv_fn(res, clusters[[i]][1L])) {
        clusters[[i]] <- c(clusters[[i]], res)
        matched <- TRUE
        break
      }
    }
    if (!matched) clusters[[length(clusters) + 1L]] <- res
  }

  probs <- vapply(clusters, function(cl) length(cl) / n, numeric(1))
  entropy <- -sum(probs * log(probs))
  list(entropy = entropy, clusters = clusters, probs = probs, n_clusters = length(clusters))
}

#' 4. 简单采样生成闭环（供语义熵与自验证候选生成复用）
generate_sample_text <- function(model, tokenizer, prompt,
                                 max_new_tokens = 24L, temperature = 1.0,
                                 max_seq_len = 64L) {
  dev <- model$tok_emb$weight$device
  clean_p <- tokenizer$clean_text_internal(prompt)
  raw_ids <- as.integer(tokenizers.bpe::bpe_encode(tokenizer$model, x = clean_p, type = "ids")[[1]]) + 1L
  current_ids <- c(tokenizer$bos_idx, raw_ids)
  max_len <- max_seq_len

  with_no_grad({
    for (step in seq_len(max_new_tokens)) {
      input_seq <- tail(current_ids, max_len)
      x_t <- torch_tensor(input_seq, dtype = torch_long(), device = dev)$unsqueeze(1L)
      out <- model(list(x = x_t, y = NULL))
      logits_vec <- out$logits[1L, out$logits$size(2L), ] / max(temperature, 1e-4)
      probs <- nnf_softmax(logits_vec, dim = -1L)
      next_id <- as.integer(torch_multinomial(probs, num_samples = 1L)$item())
      if (next_id == tokenizer$eos_idx) break
      current_ids <- c(current_ids, next_id)
    }
  })
  gen_ids <- if (length(current_ids) > length(raw_ids) + 1L) {
    current_ids[(length(raw_ids) + 2L):length(current_ids)]
  } else {
    integer(0)
  }
  tokenizer$decode(gen_ids)
}

#' 5. 外挂自验证器（Best-of-N 长度归一化对数似然重排 + 风控拒答，对应 06_self_verifier.R）
#' 注：沿用 08_benchmark.R 的词元边界拼接策略，避免 paste0 后重分词引发的边界错位
verify_candidates_rerank <- function(model, tokenizer, prompt, candidates,
                                   reject_threshold = -4.0) {
  scores <- vapply(candidates, function(cand) {
    evaluate_single_choice(model, tokenizer, prompt, cand, output_type = "logits", normalize_length = TRUE)
  }, numeric(1))

  best_idx   <- which.max(scores)
  best_score <- scores[best_idx]
  list(
    scores = scores,
    best_idx = best_idx,
    best_score = best_score,
    best_candidate = candidates[best_idx],
    rejected = (best_score < reject_threshold)
  )
}

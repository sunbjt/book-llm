# =====================================================================
# 无偏选择题基准评测核心模块（归一化对数似然与多架构路由）
# 原仓库对应：stat-llm-lab/labs/08_benchmark.R
# =====================================================================

library(torch)
library(jsonlite)

#' 无 BOS/EOS 包裹的纯内容 BPE 编码（对应 BPETokenizer$encode_raw）
encode_raw_bpe <- function(tokenizer, text) {
  clean_txt <- tokenizer$clean_text_internal(text)
  res <- tokenizers.bpe::bpe_encode(tokenizer$model, x = clean_txt, type = "ids")[[1]]
  as.integer(res) + 1L
}

#' 统一计算单条选择题选项的条件对数似然得分
#' 支持 Causal LM / MoE ("logits")、LRP / JEPA ("pred") 与 Contrastive ("contrastive") 三路打分
#'
#' @param model 已加载权重并处于 eval() 状态的 R torch 模型
#' @param tokenizer BPETokenizer 实例
#' @param prompt 题干字符串
#' @param choice_text 单个候选答案字符串
#' @param output_type "logits" | "pred" | "contrastive"
#' @param normalize_length 是否按选项 Token 数 C 做长度归一化（TRUE 消除短选项偏置）
evaluate_single_choice <- function(model, tokenizer, prompt, choice_text,
                                   output_type = "logits",
                                   normalize_length = TRUE) {
  prompt_tokens <- c(tokenizer$bos_idx, encode_raw_bpe(tokenizer, prompt))
  choice_tokens <- encode_raw_bpe(tokenizer, choice_text)

  P <- length(prompt_tokens)
  C <- length(choice_tokens)
  if (C <= 0L) return(-Inf)

  full_tokens <- c(prompt_tokens, choice_tokens)
  N <- length(full_tokens)
  dev <- model$tok_emb$weight$device

  with_no_grad({
    input_tensor <- torch_tensor(full_tokens, dtype = torch_long(), device = dev)$unsqueeze(1L)

    if (output_type == "logits") {
      out <- model(list(x = input_tensor, y = NULL))
      logits_full <- out$logits
    } else if (output_type == "contrastive") {
      # 严格对齐第 9 章推理路径：L2 归一化后除以温度参数
      h <- model$encode(input_tensor)
      pred_2d <- model$predictor(h)$squeeze(1L)
      pred_norm <- nnf_normalize(pred_2d, p = 2, dim = -1L)
      emb_norm  <- nnf_normalize(model$tok_emb$weight, p = 2, dim = -1L)
      cos_sim   <- torch_matmul(pred_norm, emb_norm$t())
      logits_full <- (cos_sim / model$temperature)$unsqueeze(1L)
    } else {
      # LRP / JEPA：通过预测头特征 pred 与词嵌入转置内积还原 logits
      out <- model(list(x = input_tensor, y = NULL))
      logits_full <- torch_matmul(out$pred, model$tok_emb$weight$t())
    }

    V <- logits_full$size(-1L)
    logits_2d    <- logits_full$contiguous()$view(c(N, V))
    log_probs_2d <- nnf_log_softmax(logits_2d, dim = -1L)

    # 关键错位切片：位置 P 的预测输出对应 token P+1（即选项第 1 个 token）
    shift_log_probs <- log_probs_2d$narrow(dim = 1L, start = P, length = C)$contiguous()$view(c(C, V))
    shift_targets   <- torch_tensor(choice_tokens, dtype = torch_long(), device = dev)$view(c(C, 1L))
    target_log_probs <- torch_gather(shift_log_probs, dim = -1L, index = shift_targets)

    total_score <- as.numeric(target_log_probs$sum()$item())
    if (normalize_length) total_score / C else total_score
  })
}

#' 批量对单题全部选项打分并返回向量
evaluate_choices <- function(model, tokenizer, prompt, choices,
                             output_type = "logits",
                             normalize_length = TRUE) {
  vapply(
    choices,
    function(ch) evaluate_single_choice(model, tokenizer, prompt, ch, output_type, normalize_length),
    numeric(1)
  )
}

#' 对单道题的四个候选依次打分并返回明细（含 Token 长度、原始与归一化总分）
evaluate_question_detail <- function(model, tokenizer, prompt, choices,
                                     output_type = "logits") {
  n_c <- length(choices)
  raw_sum <- numeric(n_c)
  norm_avg <- numeric(n_c)
  tok_len <- integer(n_c)
  for (i in seq_len(n_c)) {
    c_toks <- encode_raw_bpe(tokenizer, choices[i])
    tok_len[i] <- length(c_toks)
    norm_avg[i] <- evaluate_single_choice(model, tokenizer, prompt, choices[i], output_type, TRUE)
    raw_sum[i]  <- norm_avg[i] * tok_len[i]
  }
  data.frame(
    choice_idx = seq_len(n_c),
    choice = choices,
    n_tokens = tok_len,
    raw_loglik = round(raw_sum, 3),
    norm_loglik = round(norm_avg, 3),
    stringsAsFactors = FALSE
  )
}

#' 批量评测 JSONL 选择题，同时对比“无归一化 vs 长度归一化”的选型差异
evaluate_benchmark_ablation <- function(model, tokenizer, jsonl_path, output_type = "logits") {
  ds <- jsonlite::stream_in(file(jsonl_path), verbose = FALSE)
  n_q <- nrow(ds)
  rows <- vector("list", n_q)
  for (i in seq_len(n_q)) {
    ch <- if (is.matrix(ds$choices)) as.character(ds$choices[i, ]) else as.character(unlist(ds$choices[[i]]))
    true_idx <- as.integer(ds$answer[i]) + 1L
    det <- evaluate_question_detail(model, tokenizer, ds$question[i], ch, output_type)
    pick_raw  <- which.max(det$raw_loglik)
    pick_norm <- which.max(det$norm_loglik)
    rows[[i]] <- data.frame(
      id = ds$id[i],
      category = ds$category[i],
      subcategory = ds$subcategory[i],
      true_idx = true_idx,
      true_len = det$n_tokens[true_idx],
      pick_raw = pick_raw,
      pick_raw_len = det$n_tokens[pick_raw],
      pick_norm = pick_norm,
      pick_norm_len = det$n_tokens[pick_norm],
      correct_raw = (pick_raw == true_idx),
      correct_norm = (pick_norm == true_idx),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

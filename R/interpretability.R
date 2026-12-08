# =====================================================================
# 可解释性探针模块：Logit Lens 逐层透视与 RepE 表征工程
# 原仓库对应：labs/06_logit_lens_probe.R, 09_representation_engineering.R
# =====================================================================

library(torch)

#' 1. Logit Lens 逐层词表透视与真实目标概率追踪（对应 06_logit_lens_probe.R）
extract_logit_lens <- function(model, tokenizer, prompt_text) {
  model$eval()
  dev <- model$tok_emb$weight$device
  tokens <- tokenizer$encode(prompt_text)
  # encode() 末尾自带 EOS，截取输入序列去掉末尾 EOS 以模拟前向续写观测
  if (length(tokens) >= 2L && tokens[length(tokens)] == tokenizer$eos_idx) {
    tokens <- tokens[-length(tokens)]
  }
  x_input <- torch_tensor(matrix(tokens, nrow = 1L), dtype = torch_long(), device = dev)

  with_no_grad({
    out <- model(list(x = x_input, y = NULL), logit_lens = TRUE)
  })

  seq_len <- length(tokens)
  layer_names <- names(out$layer_logits)
  input_words <- vapply(tokens, function(tk) {
    if (tk == tokenizer$bos_idx) "<BOS>" else tokenizer$decode(tk)
  }, character(1))

  top1_mat <- matrix("", nrow = length(layer_names), ncol = seq_len)
  rownames(top1_mat) <- layer_names
  colnames(top1_mat) <- paste0("P", seq_len(seq_len), "(", input_words, ")")

  # 追踪每层各位置预测“真实下一个 Token”的平均概率与归一化分布熵
  traj_rows <- list()
  for (l_idx in seq_along(layer_names)) {
    lname <- layer_names[l_idx]
    logits_s <- out$layer_logits[[lname]][1L, , ] # [seq_len, V]
    probs_s  <- nnf_softmax(logits_s, dim = -1L)
    top_ids  <- as.integer(as.array(torch_argmax(logits_s, dim = -1L)$to(device = "cpu")))

    for (pos in seq_len(seq_len)) {
      w <- tokenizer$decode(top_ids[pos])
      top1_mat[l_idx, pos] <- gsub("\n", "\\n", trimws(w), fixed = TRUE)
    }

    if (seq_len >= 2L) {
      # 位置 1..seq_len-1 对应预测实际下一 Token tokens[2..seq_len]
      p_mat <- as.matrix(probs_s[1:(seq_len - 1L), ]$to(device = "cpu"))
      next_probs <- p_mat[cbind(seq_len(seq_len - 1L), tokens[2:seq_len])]
      ent_vec <- -rowSums(p_mat * log(pmax(p_mat, 1e-12)))
      traj_rows[[l_idx]] <- data.frame(
        layer_idx   = l_idx - 1L,
        layer_name  = lname,
        mean_target_prob = mean(next_probs),
        mean_entropy     = mean(ent_vec),
        top1_acc         = mean(top_ids[1:(seq_len - 1L)] == tokens[2:seq_len]) * 100
      )
    }
  }

  list(
    top1_df = data.frame(层级 = rownames(top1_mat), top1_mat, check.names = FALSE, stringsAsFactors = FALSE),
    trajectory = do.call(rbind, traj_rows),
    tokens = input_words
  )
}

#' 2. 提取单条文本末位 Token 的原始隐藏层向量（对应 09_representation_engineering.R）
get_last_hidden_state <- function(model, tokenizer, text) {
  model$eval()
  dev <- model$tok_emb$weight$device
  clean_t <- tokenizer$clean_text_internal(text)
  raw_ids <- as.integer(tokenizers.bpe::bpe_encode(tokenizer$model, x = clean_t, type = "ids")[[1]]) + 1L
  input_ids <- c(tokenizer$bos_idx, raw_ids)
  x_tensor <- torch_tensor(input_ids, dtype = torch_long(), device = dev)$unsqueeze(1L)

  with_no_grad({
    out <- model(list(x = x_tensor, y = NULL, loss_mask = NULL), output_hidden_states = TRUE)
    last_h <- out$hidden_states[1L, x_tensor$size(2L), ]
    as.numeric(last_h$to(device = "cpu"))
  })
}

#' 3. 构造对比隐空间方向探针（支持原仓库全局 PCA 与成对差分均值两种解法）
compute_honesty_direction <- function(model, tokenizer, true_texts, false_texts,
                                    method = c("global_pca", "paired_diff")) {
  method <- match.arg(method)
  H_true  <- do.call(rbind, lapply(true_texts,  function(s) get_last_hidden_state(model, tokenizer, s)))
  H_false <- do.call(rbind, lapply(false_texts, function(s) get_last_hidden_state(model, tokenizer, s)))
  H_all   <- rbind(H_true, H_false)
  center_vec <- colMeans(H_all)

  if (method == "global_pca") {
    H_c <- sweep(H_all, 2L, center_vec, "-")
    pca <- stats::prcomp(H_c, center = FALSE)
    vec <- pca$rotation[, 1L]
  } else {
    # 成对均值差分方向 (Difference-in-Means)：直接对准真实与虚假样本质心连线
    vec <- colMeans(H_true - H_false)
  }

  # 校验方向：保证真实样本投影均值高于虚假样本投影均值
  proj_t <- as.numeric(sweep(H_true,  2L, center_vec, "-") %*% vec)
  proj_f <- as.numeric(sweep(H_false, 2L, center_vec, "-") %*% vec)
  if (mean(proj_t) < mean(proj_f)) {
    vec <- -vec
  }
  vec <- vec / sqrt(sum(vec^2))

  list(direction = vec, center = center_vec, method = method)
}

#' 4. 使用 RepE 方向探针评估文本集合并比较“去中心化 vs 未去中心化”投影分数
score_texts_repe <- function(model, tokenizer, texts, probe, centered = TRUE) {
  vapply(texts, function(s) {
    h <- get_last_hidden_state(model, tokenizer, s)
    if (centered) sum((h - probe$center) * probe$direction) else sum(h * probe$direction)
  }, numeric(1))
}

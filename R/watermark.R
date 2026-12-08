# =====================================================================
# 绿名单统计水印与二项分布假设检验模块
# 原仓库对应：stat-llm-lab/labs/05_logit_biasing.R
# =====================================================================

library(torch)

#' 1. 基于上下文滑动哈希伪随机切分红绿名单（不污染外部全局 RNG）
#'
#' @param context_tokens 前 k 个上下文词元 ID 向量
#' @param vocab_size 词表大小 V
#' @param key 厂商保密水印私钥
#' @param gamma 绿名单比例（默认 0.50）
get_green_list <- function(context_tokens, vocab_size, key = 421337L, gamma = 0.5) {
  has_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
  on.exit({
    if (has_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)

  h <- sum(as.numeric(context_tokens) * seq_along(context_tokens)) + as.numeric(key)
  seed_int <- abs(as.integer(h %% 2147483647))
  if (is.na(seed_int) || seed_int == 0L) seed_int <- 1L
  set.seed(seed_int)

  green_size <- floor(vocab_size * gamma)
  sample.int(vocab_size, size = green_size)
}

#' 2. 注入绿名单 Logit 偏置并执行因果采样（支持 Causal LM 与 LRP 模型）
#'
#' @param use_watermark 是否启用水印
#' @param watermark_delta 对绿名单 Logit 添加的静态偏置 delta（加在 Temperature 缩放前）
generate_with_watermark <- function(model, tokenizer, prompt,
                                    max_new_tokens = 64L,
                                    temperature = 0.7,
                                    top_k = 10L,
                                    rep_penalty = 1.15,
                                    use_watermark = TRUE,
                                    watermark_delta = 2.0,
                                    watermark_gamma = 0.5,
                                    watermark_key = 421337L,
                                    watermark_k = 1L,
                                    max_seq_len = 64L) {
  model$eval()
  dev <- model$tok_emb$weight$device
  vocab_size <- model$tok_emb$weight$size(1L)

  clean_p <- tokenizer$clean_text_internal(prompt)
  p_ids <- as.integer(tokenizers.bpe::bpe_encode(tokenizer$model, x = clean_p, type = "ids")[[1]]) + 1L
  prompt_ids <- c(tokenizer$bos_idx, p_ids)
  current_ids <- prompt_ids
  gen_ids <- integer(0)
  step_entropies <- numeric(0)
  step_logprobs  <- numeric(0)

  with_no_grad({
    for (step in seq_len(max_new_tokens)) {
      input_seq <- tail(current_ids, max_seq_len)
      x_tensor <- torch_tensor(input_seq, dtype = torch_long(), device = dev)$unsqueeze(1L)
      out <- model(list(x = x_tensor, y = NULL))
      seq_len <- x_tensor$size(2L)

      # 同时兼容 Causal LM (out$logits) 与 LRP (out$pred)
      raw_logits <- if (!is.null(out$logits)) {
        out$logits[1L, seq_len, ]$clone()
      } else {
        torch_matmul(out$pred[1L, seq_len, ]$unsqueeze(1L), model$tok_emb$weight$t())$squeeze(1L)
      }

      # 记录未加水印前的原始语言模型分布熵与对数概率基线（用于质量评估）
      raw_probs <- nnf_softmax(raw_logits, dim = -1L)
      raw_ent   <- -as.numeric((raw_probs * torch_log(torch_clamp(raw_probs, min = 1e-12)))$sum()$item())
      raw_lps   <- nnf_log_softmax(raw_logits, dim = -1L)

      logits <- raw_logits
      # 关键顺序：先叠加绿名单偏置 delta，再除温度与施加重罚/Top-K
      if (use_watermark && length(current_ids) >= watermark_k && watermark_delta != 0.0) {
        ctx <- tail(current_ids, watermark_k)
        green_idx <- get_green_list(ctx, vocab_size, key = watermark_key, gamma = watermark_gamma)
        logits[green_idx] <- logits[green_idx] + watermark_delta
      }

      logits <- logits / max(temperature, 1e-4)

      if (rep_penalty != 1.0) {
        for (pid in unique(current_ids)) {
          val <- as.numeric(logits[pid]$item())
          logits[pid] <- if (val < 0) val * rep_penalty else val / rep_penalty
        }
      }

      if (top_k > 0L && top_k < vocab_size) {
        kth_val <- torch_topk(logits, k = top_k)[[1]][top_k]
        logits <- torch_where(logits < kth_val, torch_tensor(-Inf, device = dev), logits)
      }

      probs <- nnf_softmax(logits, dim = -1L)
      next_id <- as.integer(torch_multinomial(probs, num_samples = 1L)$item())
      if (next_id == tokenizer$eos_idx) break

      step_entropies <- c(step_entropies, raw_ent)
      step_logprobs  <- c(step_logprobs, as.numeric(raw_lps[next_id]$item()))
      current_ids    <- c(current_ids, next_id)
      gen_ids        <- c(gen_ids, next_id)
    }
  })

  list(
    prompt_ids    = prompt_ids,
    gen_ids       = gen_ids,
    text          = tokenizer$decode(gen_ids),
    mean_entropy  = if (length(step_entropies) > 0L) mean(step_entropies) else NA_real_,
    mean_logprob  = if (length(step_logprobs) > 0L) mean(step_logprobs) else NA_real_
  )
}

#' 3. 隔离 Prompt 并执行单侧二项正态近似 Z-Score 统计校验
#'
#' @return 列表：n_tokens, green_hits, hit_rate, z_score, p_value, detected
verify_watermark <- function(prompt_ids, gen_ids, vocab_size,
                             watermark_key = 421337L,
                             watermark_gamma = 0.5,
                             watermark_k = 1L,
                             z_threshold = 2.0) {
  n_total <- length(gen_ids)
  if (n_total <= 0L) {
    return(list(n_tokens = 0L, green_hits = 0L, hit_rate = NA_real_,
                z_score = 0.0, p_value = 1.0, detected = FALSE))
  }

  full_ids   <- c(prompt_ids, gen_ids)
  prompt_len <- length(prompt_ids)
  green_hits <- 0L

  for (i in seq_len(n_total)) {
    curr_idx <- prompt_len + i
    if (curr_idx - watermark_k < 1L) next
    ctx <- full_ids[(curr_idx - watermark_k):(curr_idx - 1L)]
    green_idx <- get_green_list(ctx, vocab_size, key = watermark_key, gamma = watermark_gamma)
    if (gen_ids[i] %in% green_idx) green_hits <- green_hits + 1L
  }

  expected_hits <- n_total * watermark_gamma
  std_dev       <- sqrt(n_total * watermark_gamma * (1.0 - watermark_gamma))
  z_score       <- (green_hits - expected_hits) / std_dev
  # 使用 lower.tail = FALSE，避免大 Z 值时 1 - pnorm(z) 发生浮点下溢失真为 0
  p_value       <- stats::pnorm(z_score, lower.tail = FALSE)

  list(
    n_tokens   = n_total,
    green_hits = green_hits,
    hit_rate   = green_hits / n_total,
    z_score    = z_score,
    p_value    = p_value,
    detected   = (z_score >= z_threshold)
  )
}

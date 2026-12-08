# =====================================================================
# 第 1 章可运行 Toy 脚本：零基础朴素自回归语言模型（无 RoPE/SwiGLU/SDPA）
# 运行方式：
#   Rscript scripts/toy_ch01_llm_intuition.R
# =====================================================================

source("R/config.R")
torch_manual_seed(42)

env <- detect_lab_env()
cat(sprintf("当前运行模式: %s\n", env$mode))

# 1. 构建极简教学词表（Token <-> ID 映射）
vocab <- c("<BOS>", "今天", "天气", "晴朗", "适合", "出门", "散步", "下雨", "在家", "看书")
id2tok <- function(ids) vocab[ids]
tok2id <- function(toks) match(toks, vocab)

# 两条训练短句（每条 6 个词元）
corpus_tokens <- list(
  c("<BOS>", "今天", "天气", "晴朗", "出门", "散步"),
  c("<BOS>", "今天", "下雨", "适合", "在家", "看书")
)
corpus_ids <- lapply(corpus_tokens, tok2id)

# 构造自回归 (x, y) 样本对：用前 t 个词预测第 t+1 个词
x_train <- torch_tensor(do.call(rbind, lapply(corpus_ids, function(s) s[1:5])), dtype = torch_long())
y_train <- torch_tensor(do.call(rbind, lapply(corpus_ids, function(s) s[2:6])), dtype = torch_long())

# 2. 朴素单头因果注意力层（仅使用基础矩阵乘与下三角掩码）
NaiveCausalAttention <- nn_module(
  "NaiveCausalAttention",
  initialize = function(dim) {
    self$dim <- dim
    self$q_proj <- nn_linear(dim, dim, bias = FALSE)
    self$k_proj <- nn_linear(dim, dim, bias = FALSE)
    self$v_proj <- nn_linear(dim, dim, bias = FALSE)
    self$out_proj <- nn_linear(dim, dim, bias = FALSE)
  },
  forward = function(x) {
    # x: [B, S, D]
    S <- x$size(2)
    q <- self$q_proj(x)
    k <- self$k_proj(x)
    v <- self$v_proj(x)

    # 缩放点积相似度: [B, S, S]
    scores <- torch_matmul(q, k$transpose(-2, -1)) / sqrt(self$dim)

    # 下三角因果掩码：禁止位置 t 看到 t+1 及之后的未来词元
    causal_mask <- torch_tril(torch_ones(S, S, device = x$device))
    scores <- scores$masked_fill(causal_mask == 0, -1e9)

    attn_weights <- nnf_softmax(scores, dim = -1) # [B, S, S]
    context <- torch_matmul(attn_weights, v)      # [B, S, D]
    list(out = self$out_proj(context), weights = attn_weights)
  }
)

# 3. 朴素极简大语言模型（绝对位置嵌入 + LayerNorm + 单层注意力 + ReLU FFN）
NaiveTinyLM <- nn_module(
  "NaiveTinyLM",
  initialize = function(vocab_size, dim = 24, max_seq_len = 16) {
    self$tok_emb <- nn_embedding(vocab_size, dim)
    self$pos_emb <- nn_embedding(max_seq_len, dim)
    self$norm1 <- nn_layer_norm(dim)
    self$attn <- NaiveCausalAttention(dim)
    self$norm2 <- nn_layer_norm(dim)
    self$ffn <- nn_sequential(
      nn_linear(dim, dim * 2),
      nn_relu(),
      nn_linear(dim * 2, dim)
    )
    self$lm_head <- nn_linear(dim, vocab_size, bias = FALSE)
  },
  forward = function(idx) {
    B <- idx$size(1); S <- idx$size(2)
    pos <- torch_arange(1, S, dtype = torch_long(), device = idx$device)$unsqueeze(1)
    h <- self$tok_emb(idx) + self$pos_emb(pos)

    attn_res <- self$attn(self$norm1(h))
    h <- h + attn_res$out                  # 残差连接 1：跨词元汇总信息
    h <- h + self$ffn(self$norm2(h))       # 残差连接 2：单词元独立消化

    logits <- self$lm_head(h)              # [B, S, vocab_size]
    list(logits = logits, attn_weights = attn_res$weights)
  }
)

model <- NaiveTinyLM(vocab_size = length(vocab), dim = 24)
optimizer <- optim_adamw(model$parameters, lr = 0.03)

# 4. 极简训练循环（120 步，CPU 约 0.5 秒）
for (step in seq_len(120)) {
  optimizer$zero_grad()
  out <- model(x_train)
  loss <- nnf_cross_entropy(out$logits$view(c(-1, length(vocab))), y_train$view(-1))
  loss$backward()
  optimizer$step()
  if (step %in% c(1, 30, 60, 120)) {
    cat(sprintf("Step %3d | Cross-Entropy Loss: %.4f\n", step, loss$item()))
  }
}

# 5. 自回归逐词生成演示
generate_greedy <- function(model, prompt_tokens, max_new_tokens = 4) {
  model$eval()
  ids <- tok2id(prompt_tokens)
  with_no_grad({
    for (i in seq_len(max_new_tokens)) {
      idx <- torch_tensor(matrix(ids, nrow = 1), dtype = torch_long())
      logits <- model(idx)$logits
      next_logits <- logits[1, length(ids), ]
      next_id <- as.integer(torch_argmax(next_logits)$item())
      ids <- c(ids, next_id)
    }
  })
  id2tok(ids)
}

cat("\n--- 自回归续写测试 ---\n")
cat("提示词: <BOS> 今天 天气 -> 生成结果:",
    paste(generate_greedy(model, c("<BOS>", "今天", "天气"), 3), collapse = " "), "\n")
cat("提示词: <BOS> 今天 下雨 -> 生成结果:",
    paste(generate_greedy(model, c("<BOS>", "今天", "下雨"), 3), collapse = " "), "\n")

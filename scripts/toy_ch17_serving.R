# =====================================================================
# 第 17 章可运行 Toy 脚本：双后端异步事件循环流 + CPU 线程压测
# 运行方式：
#   Rscript scripts/toy_ch17_serving.R
# =====================================================================

library(later)
source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/lrp_model.R")
source("R/web_serving.R")

torch_manual_seed(42)
set.seed(42)

# 1. 基础组件与标点防御自检
cat("=== 1. 提示词闭环与首 Token 幽灵标点过滤校验 ===\n")
cat("无标点输入:", ensure_prompt_punctuation("写一段代码"), "\n")
cat("已有问号  :", ensure_prompt_punctuation("什么是决策树？"), "\n")
st <- new.env(parent = emptyenv()); st$first_visible <- TRUE
cat("过滤前导逗号:", shQuote(filter_ghost_punct("，你好", st)), "| first_visible=", st$first_visible, "\n")

# 2. 训练轻量双后端 Toy 模型并通过 later 事件循环实测异步逐词流
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("ch17_srv_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_pretrain.bin")

writeLines(isolate_punct_spaces(texts), corpus_txt)
uniq_chars <- length(unique(unlist(strsplit(paste(texts, collapse = ""), ""))))
toy_vocab <- uniq_chars + 45L
tokenizer <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = toy_vocab)
invisible(pack_tokens_bin(tokenizer, texts, bin_file, block_target = 32L))
ds <- BinDataset(bin_file, seq_len = 32L)
x_all <- torch_stack(lapply(seq_len(length(ds)), function(i) ds$.getitem(i)$x$x))
y_all <- torch_stack(lapply(seq_len(length(ds)), function(i) ds$.getitem(i)$y))

m_causal <- CausalLM(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 64L)
m_lrp    <- LRPModel(toy_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 64L)

for (m in list(m_causal, m_lrp)) {
  opt <- optim_adamw(m$parameters, lr = 4e-3)
  m$train()
  for (ep in seq_len(20L)) {
    opt$zero_grad()
    loss <- m(list(x = x_all, y = y_all))$loss
    loss$backward()
    opt$step()
  }
  m$eval()
}

run_async_stream_test <- function(model, backend) {
  done <- FALSE
  chunks <- character(0)
  generate_stream_async(
    model, tokenizer, "梯度下降算法沿",
    backend = backend, max_new_tokens = 12L, temperature = 0.3, top_k = 5L, max_seq_len = 64L,
    on_token = function(tok) chunks <<- c(chunks, tok),
    on_done  = function() done <<- TRUE
  )
  t0 <- proc.time()[["elapsed"]]
  while (!done && (proc.time()[["elapsed"]] - t0) < 15) {
    later::run_now(timeoutSecs = 0.05)
  }
  list(n_chunks = length(chunks), text = paste0(chunks, collapse = ""))
}

cat("\n=== 2. later::later 双后端异步逐词流测试 ===\n")
res_c <- run_async_stream_test(m_causal, "causal")
res_l <- run_async_stream_test(m_lrp,    "lrp")
cat(sprintf("Causal 后端 (%2d 帧): %s\n", res_c$n_chunks, res_c$text))
cat(sprintf("LRP    后端 (%2d 帧): %s\n", res_l$n_chunks, res_l$text))

# 3. 路由与 HTTP 响应自检
app <- build_httpuv_app(m_lrp, tokenizer, backend = "lrp", max_seq_len = 64L)
r_ok  <- app$call(list(PATH_INFO = "/", REQUEST_METHOD = "GET"))
r_fav <- app$call(list(PATH_INFO = "/favicon.ico", REQUEST_METHOD = "GET"))
r_404 <- app$call(list(PATH_INFO = "/unknown", REQUEST_METHOD = "GET"))
cat(sprintf("\n=== 3. httpuv 路由校验 ===\nGET / -> %d | /favicon.ico -> %d | /unknown -> %d\n",
            r_ok$status, r_fav$status, r_404$status))

# 4. Full 15M 规格 (dim=320, 8层) 独立子进程 CPU 线程压测（避免 PyTorch 进程内线程池锁定报错）
cat("\n=== 4. Full 15M 模型 CPU 单并发步长延迟 vs OMP_NUM_THREADS ===\n")
thread_opts <- c(1L, 2L, 4L, 8L)
bench_rows <- lapply(thread_opts, function(nth) {
  inner <- paste0(
    "library(torch); source('R/config.R'); source('R/lrp_model.R'); ",
    "torch_set_num_threads(", nth, "L); hp <- get_lab_hparams('full'); ",
    "m <- LRPModel(hp$vocab_size, hp$dim, hp$n_layers, hp$n_heads, hp$seq_len); m$eval(); ",
    "x <- torch_randint(1L, hp$vocab_size, c(1L, 64L), dtype=torch_long()); ",
    "invisible(with_no_grad({ m(list(x=x)); m(list(x=x)) })); ",
    "t0 <- proc.time()[['elapsed']]; ",
    "invisible(with_no_grad({ for(i in 1:15) { o <- m(list(x=x)); invisible(as.numeric(o$pred[1L,64L,1L]$item())) } })); ",
    "el <- proc.time()[['elapsed']]-t0; cat(round(el/15*1000, 1), round(15/el, 1), '\\n')"
  )
  cmd <- sprintf("OMP_NUM_THREADS=%d Rscript -e %s", nth, shQuote(inner))
  out_line <- tail(system(cmd, intern = TRUE), 1L)
  vals <- as.numeric(strsplit(trimws(out_line), "\\s+")[[1]])
  data.frame(threads = nth, ms_per_token = vals[1], tok_per_sec = vals[2])
})
print(do.call(rbind, bench_rows))

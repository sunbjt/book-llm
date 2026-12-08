# =====================================================================
# 第 17 章独立 Web 服务启动脚本：本地 CPU 异步流式对话 Demo
# 运行方式：
#   OMP_NUM_THREADS=2 Rscript scripts/serve_demo.R
# 浏览器访问 http://127.0.0.1:8080/（按 Ctrl+C 停止）
# =====================================================================

library(httpuv)
library(later)
source("R/config.R")
source("R/tokenizer.R")
source("R/causal_lm.R")
source("R/lrp_model.R")
source("R/web_serving.R")

torch_set_num_threads(2L)

# 使用轻量语料快速装配演示底座（生产环境可替换为 checkpoints/*.pt 权重加载）
texts <- readLines("data-sample/ch04_audit_corpus.txt", warn = FALSE)
texts <- texts[nzchar(trimws(texts))]

tmp_dir <- tempfile("llm_srv_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "demo_bpe.model")
writeLines(isolate_punct_spaces(texts), corpus_txt)

uniq_chars <- length(unique(unlist(strsplit(paste(texts, collapse = ""), ""))))
demo_vocab <- uniq_chars + 45L
tokenizer  <- BPETokenizer$new(corpus_file = corpus_txt, model_file = bpe_file, vocab_size = demo_vocab)
model      <- LRPModel(demo_vocab, dim = 64L, n_layers = 2L, n_heads = 4L, max_seq_len = 64L)
model$eval()

app <- build_httpuv_app(model, tokenizer, backend = "lrp", max_seq_len = 64L)
server <- httpuv::startServer(host = "127.0.0.1", port = 8080L, app = app)
cat("异步流式服务已就绪: http://127.0.0.1:8080/\n")

while (TRUE) {
  httpuv::service(100L)
  Sys.sleep(0.01)
}

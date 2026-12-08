# =====================================================================
# BPE 分词器与二进制 Token 流打包模块
# 原仓库对应：stat-llm-lab/utils/BPETokenizer.R, utils/token_prep.R
# =====================================================================

library(R6)
library(tokenizers.bpe)

#' 中文友好型标点空格隔离（供训练语料准备与编码共用）
isolate_punct_spaces <- function(text_vec) {
  punct_pattern <- "([,.:;!?\"'()\\{\\}\\[\\]，。！？；：—（）《》“”‘’、])"
  clean_vec <- gsub(punct_pattern, " \\1 ", text_vec, perl = TRUE)
  gsub("\\s+", " ", trimws(clean_vec), perl = TRUE)
}

BPETokenizer <- R6Class(
  "BPETokenizer",
  public = list(
    model_path = NULL,
    model = NULL,
    vocab_size = NULL,

    # R 端 1-based 索引（对齐 nn_embedding）
    pad_idx = 1L,
    unk_idx = 2L,
    bos_idx = 3L,
    eos_idx = 4L,

    initialize = function(corpus_file = NULL, model_file = "models/bpe_16k.model", vocab_size = 16384L) {
      self$model_path <- model_file
      self$vocab_size <- as.integer(vocab_size)

      if (!file.exists(model_file)) {
        if (is.null(corpus_file) || !file.exists(corpus_file)) {
          stop("模型文件不存在，且未提供有效的语料路径 corpus_file。")
        }
        dir.create(dirname(model_file), recursive = TRUE, showWarnings = FALSE)
        self$model <- bpe(
          x = corpus_file,
          model_path = model_file,
          vocab_size = self$vocab_size,
          coverage = 0.9999,
          # C++ 底层严格使用 0-based 索引
          pad_id = 0L,
          unk_id = 1L,
          bos_id = 2L,
          eos_id = 3L
        )
      } else {
        self$model <- bpe_load_model(model_file)
      }
    },

    # 中文友好型预处理：在标点前后补空格，防止高频标点与邻接汉字黏连膨胀词表
    clean_text_internal = function(text_vec) {
      isolate_punct_spaces(text_vec)
    },

    encode = function(text) {
      clean_text <- self$clean_text_internal(text)
      res <- bpe_encode(self$model, x = clean_text, type = "ids")[[1]]
      ids <- as.integer(res) + 1L
      c(self$bos_idx, ids, self$eos_idx)
    },

    encode_raw = function(text_vector) {
      clean_vector <- self$clean_text_internal(text_vector)
      res_list <- bpe_encode(self$model, x = clean_vector, type = "ids")
      lapply(res_list, function(x) as.integer(x) + 1L)
    },

    decode = function(ids, clean = TRUE) {
      raw_ids <- as.integer(ids) - 1L
      decoded <- bpe_decode(self$model, x = raw_ids)
      if (!clean) return(decoded)

      decoded <- gsub("<BOS>|<EOS>|<PAD>|<UNK>", "", decoded, perl = TRUE)
      # 还原：消除汉字与汉字、汉字与中文标点之间被插入的多余空格
      # 显式加 (*UTF) 前缀，确保纯 ASCII 子词在 PCRE2 下也启用 UTF-8 码点解析
      cjk_pattern <- "(*UTF)(?<=[\\x{4e00}-\\x{9fa5}\\x{3000}-\\x{303f}\\x{ff00}-\\x{ffef}])\\s+(?=[\\x{4e00}-\\x{9fa5}\\x{3000}-\\x{303f}\\x{ff00}-\\x{ffef}])"
      decoded <- gsub(cjk_pattern, "", decoded, perl = TRUE)
      decoded <- gsub("(?<=[a-zA-Z0-9])\\s+(?=[,.?!:;/()])", "", decoded, perl = TRUE)
      decoded <- gsub("(?<=[(.])\\s+(?=[a-zA-Z0-9])", "", decoded, perl = TRUE)
      trimws(decoded)
    }
  )
)

#' 评估分词器在语料上的压缩效率与未登录词（UNK）占比
evaluate_tokenizer <- function(tokenizer, texts) {
  id_list <- lapply(texts, tokenizer$encode)
  all_ids <- unlist(id_list, use.names = FALSE)
  total_tokens <- length(all_ids)
  unk_ratio <- sum(all_ids == tokenizer$unk_idx) / total_tokens
  total_chars <- sum(nchar(texts, type = "chars"))

  list(
    total_tokens = total_tokens,
    total_chars = total_chars,
    unk_ratio = unk_ratio,
    compression_ratio = total_tokens / total_chars
  )
}

#' 全局 Packing 无缝拼接写入 2-byte 小端二进制 Token 流（仅末端对齐）
pack_tokens_bin <- function(tokenizer, texts, bin_path, block_target = 512L) {
  dir.create(dirname(bin_path), recursive = TRUE, showWarnings = FALSE)
  con_bin <- file(bin_path, "wb")

  id_list <- lapply(texts, function(txt) c(tokenizer$encode(txt), tokenizer$eos_idx))
  all_ids <- unlist(id_list, use.names = FALSE)
  writeBin(as.integer(all_ids), con_bin, size = 2L, endian = "little")

  n_raw <- length(all_ids)
  rem <- n_raw %% block_target
  pad_len <- if (rem > 0L) block_target - rem else 0L
  if (pad_len > 0L) {
    writeBin(as.integer(rep(tokenizer$pad_idx, pad_len)), con_bin, size = 2L, endian = "little")
  }
  close(con_bin)

  list(
    raw_tokens = n_raw,
    pad_tokens = pad_len,
    total_tokens = n_raw + pad_len,
    blocks = (n_raw + pad_len) %/% block_target,
    file_bytes = file.info(bin_path)$size
  )
}

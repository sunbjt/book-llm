# =====================================================================
# 数据清洗与 MinHash+LSH 去重教学模块
# 原仓库对应：stat-llm-lab/tidydata/01_clean_data.R, 02_deduplication.R, filter_lines.R
# =====================================================================

library(stringr)
library(data.table)
library(textreuse)

#' 基础文本规范化（HTML 清理、引号统一、连续换行压缩）
clean_text_vec <- function(text_vec) {
  text_vec <- str_replace_all(text_vec, "<[^>]*>", "")
  text_vec <- str_replace_all(text_vec, "&[a-zA-Z0-9#]+;", "")
  text_vec <- str_replace_all(text_vec, "「", "\"")
  text_vec <- str_replace_all(text_vec, "」", "\"")
  text_vec <- str_replace_all(text_vec, "\\n+", "\n")
  trimws(text_vec)
}

#' 双轨规则审计：同时返回保留标志与被拦截原因
#'
#' @param text_vec 已规范化的文本向量
#' @param min_chars 最小字符长度阈值
#' @param min_han_ratio 最低汉字纯度比例
audit_dirty_rules <- function(text_vec, min_chars = 25L, min_han_ratio = 0.5) {
  char_len <- nchar(text_vec)
  han_cnt <- str_count(text_vec, "\\p{Han}")
  alpha_cnt <- str_count(text_vec, "[a-zA-Z]")
  han_ratio <- han_cnt / (han_cnt + alpha_cnt + 1e-5)

  hit_short <- is.na(char_len) | (char_len < min_chars)
  hit_low_han <- is.na(han_ratio) | (han_ratio < min_han_ratio)

  # 原仓库 filter_lines.R 中的三类高风险模式：
  # 1. 译名间隔号实体断崖；2. 高频繁体字探针；3. 提示词泄露/模板套话
  pattern_name <- "[\\x{4e00}-\\x{9fa5}]+[\\x{00b7}\\x{2022}\\x{2027}][\\x{4e00}-\\x{9fa5}]+"
  pattern_trad <- "[護漸這們會說過對還個為與從時進學實發動網機體點廠廣車頁見長門風飛馬鳥麥東魚愛]"
  pattern_leak <- "请回答问题|根据给定的文章|中文回答|下面的文本|提取以下|我是一个"

  hit_name <- grepl(pattern_name, text_vec, perl = TRUE)
  hit_trad <- grepl(pattern_trad, text_vec, perl = TRUE)
  hit_leak <- grepl(pattern_leak, text_vec, perl = TRUE)

  reason <- rep("PASS", length(text_vec))
  reason[hit_leak]    <- "Prompt_Leak"
  reason[hit_trad]    <- "Traditional_Chinese"
  reason[hit_name]    <- "Foreign_Translit_Name"
  reason[hit_low_han] <- "Low_Han_Purity"
  reason[hit_short]   <- "Too_Short"

  data.table(
    keep = (reason == "PASS"),
    reason = reason,
    char_len = char_len,
    han_ratio = round(han_ratio, 3)
  )
}

#' 中文字符级 Shingle 切分（修复直接调用 tokenize_ngrams 对无空格中文失效的问题）
make_char_shingles <- function(txt, k = 4L) {
  clean <- gsub("\\s+", "", txt)
  n <- nchar(clean)
  if (is.na(n) || n < k) return(character(0))
  vapply(seq_len(n - k + 1L), function(i) substr(clean, i, i + k - 1L), character(1))
}

#' MinHash + LSH 近似去重（先候选分桶碰撞，再精确 Jaccard 复核）
dedup_minhash_lsh <- function(texts, n_hashes = 100L, bands = 20L,
                              shingle_k = 4L, jaccard_thresh = 0.8) {
  stopifnot(n_hashes %% bands == 0L)
  rows_per_band <- n_hashes %/% bands
  minhash <- minhash_generator(n = n_hashes, seed = 42L)

  shingle_list <- lapply(texts, make_char_shingles, k = shingle_k)
  sig_mat <- do.call(cbind, lapply(shingle_list, function(sh) {
    if (length(sh) == 0L) return(rep(NA_integer_, n_hashes))
    minhash(sh)
  }))

  total_docs <- length(texts)
  cand_list <- vector("list", bands)
  for (b in seq_len(bands)) {
    r1 <- (b - 1L) * rows_per_band + 1L
    r2 <- b * rows_per_band
    keys <- apply(sig_mat[r1:r2, , drop = FALSE], 2, paste, collapse = "_")
    dt_b <- data.table(doc_id = seq_len(total_docs), key_str = keys)
    dt_b <- dt_b[!grepl("NA", key_str)]
    cols <- dt_b[, .(docs = list(doc_id), cnt = .N), by = key_str][cnt > 1L & cnt <= 1000L]
    if (nrow(cols) > 0L) {
      cand_list[[b]] <- rbindlist(lapply(cols$docs, function(idx) {
        cb <- combn(idx, 2L)
        data.table(doc_A = cb[1L, ], doc_B = cb[2L, ])
      }))
    }
  }

  candidates <- unique(rbindlist(cand_list))
  drop_ids <- integer(0)
  pairs_checked <- data.table(doc_A = integer(), doc_B = integer(), jaccard = numeric())

  if (nrow(candidates) > 0L) {
    jacc_vals <- vapply(seq_len(nrow(candidates)), function(i) {
      a <- shingle_list[[candidates$doc_A[i]]]
      b <- shingle_list[[candidates$doc_B[i]]]
      length(intersect(a, b)) / length(union(a, b))
    }, numeric(1))
    pairs_checked <- cbind(candidates, jaccard = round(jacc_vals, 3))
    dup_pairs <- pairs_checked[jaccard >= jaccard_thresh]
    if (nrow(dup_pairs) > 0L) {
      drop_ids <- unique(dup_pairs$doc_B)
    }
  }

  list(
    keep_idx = setdiff(seq_len(total_docs), drop_ids),
    drop_idx = sort(drop_ids),
    pairs = pairs_checked
  )
}

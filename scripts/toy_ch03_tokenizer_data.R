# =====================================================================
# 第 3 章可运行 Toy 脚本：双轨清洗 -> MinHash+LSH 去重 -> BPE 训练与 Packing
# 运行方式：
#   Rscript scripts/toy_ch03_tokenizer_data.R
# =====================================================================

source("R/data_cleaning.R")
source("R/tokenizer.R")
library(jsonlite)

# 1. 读取示例语料并执行基础清洗
lines <- readLines("data-sample/ch03_toy_corpus.jsonl", warn = FALSE)
df <- rbindlist(lapply(lines, jsonlite::fromJSON), fill = TRUE)
df[, clean_text := clean_text_vec(text)]

# 2. 双轨规则过滤（保留数据 + 拦截原因审计）
audit_res <- audit_dirty_rules(df$clean_text, min_chars = 25L, min_han_ratio = 0.5)
df <- cbind(df, audit_res)
cat("=== 规则审计结果统计 ===\n")
print(df[, .N, by = reason])

df_pass <- df[keep == TRUE]

# 3. MinHash + LSH 近似去重（bands=20, n_hashes=100, shingle_k=4）
dedup_res <- dedup_minhash_lsh(
  df_pass$clean_text,
  n_hashes = 100L, bands = 20L, shingle_k = 4L, jaccard_thresh = 0.6
)
cat("\n=== LSH 候选对与 Jaccard 复核 ===\n")
print(dedup_res$pairs)

clean_texts <- df_pass$clean_text[dedup_res$keep_idx]
cat(sprintf("\n清洗+去重后保留语料: %d / %d 篇\n", length(clean_texts), nrow(df)))

# 4. 在临时目录训练微型 BPE 分词器（先做标点隔离）
tmp_dir <- tempfile("ch03_bpe_")
dir.create(tmp_dir, recursive = TRUE)
corpus_txt <- file.path(tmp_dir, "corpus.txt")
bpe_file   <- file.path(tmp_dir, "toy_bpe.model")
bin_file   <- file.path(tmp_dir, "toy_tokens.bin")

writeLines(isolate_punct_spaces(clean_texts), corpus_txt)
tokenizer <- BPETokenizer$new(
  corpus_file = corpus_txt,
  model_file = bpe_file,
  vocab_size = 420L
)

# 5. 编码/解码往返测试与压缩率统计
sample_str <- "贝叶斯定理通过先验概率与似然函数更新后验分布。"
ids <- tokenizer$encode(sample_str)
restored <- tokenizer$decode(ids)
cat("\n=== BPE 编码解码往返 ===\n")
cat("原句:", sample_str, "\n")
cat("IDs :", paste(ids, collapse = " "), "\n")
cat("还原:", restored, "\n")

eval_res <- evaluate_tokenizer(tokenizer, clean_texts)
cat(sprintf("\n评估结果 | 总 Token: %d | UNK 占比: %.2f%% | 每百字耗费 Token: %.1f\n",
            eval_res$total_tokens, eval_res$unk_ratio * 100, eval_res$compression_ratio * 100))

# 6. 全局 Packing 写入 2-byte 小端二进制流并验证回读
pack_res <- pack_tokens_bin(tokenizer, clean_texts, bin_file, block_target = 64L)
cat(sprintf("二进制 Packing | 有效 Token: %d | 末端 PAD: %d | 对齐块数: %d | 文件字节: %d bytes\n",
            pack_res$raw_tokens, pack_res$pad_tokens, pack_res$blocks, pack_res$file_bytes))

# 验证 2-byte 整数读回一致性
con_read <- file(bin_file, "rb")
ids_back <- readBin(con_read, what = "integer", n = 12L, size = 2L, endian = "little", signed = FALSE)
close(con_read)
cat("回读前 12 个整数 ID:", paste(ids_back, collapse = " "), "\n")

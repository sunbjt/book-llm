# =====================================================================
# 纯 R 异步流式 Web 服务模块（httpuv + later + WebSocket）
# 原仓库对应：stat-llm-lab/server/0_run_ui_*.R, generate_stream_*.R
# =====================================================================

library(torch)
library(later)
library(jsonlite)

#' 1. 提示词标点自动闭环（对应 0_run_ui_lrp.R 第 107 行）
ensure_prompt_punctuation <- function(prompt) {
  p <- trimws(as.character(prompt %||% ""))
  if (!nzchar(p)) return("")
  if (!grepl("[。？！\\.\\?!]$", p)) {
    p <- paste0(p, "。")
  }
  p
}

#' 2. 首 Token 幽灵标点拦截（仅净化推送给前端的可见首字符，不篡改上下文张量）
filter_ghost_punct <- function(token_text, state) {
  if (isTRUE(state$first_visible)) {
    cleaned <- sub("^[[:space:][:punct:]。？！，、：；]+", "", token_text, perl = TRUE)
    if (nchar(cleaned) > 0L) {
      state$first_visible <- FALSE
    }
    return(cleaned)
  }
  token_text
}

#' 3. 统一双后端（Causal LM / LRP）异步逐词流式生成器
#' 采用 new.env(parent = emptyenv()) 隔离可变状态，配合 later::later 让出事件循环控制权
generate_stream_async <- function(model, tokenizer, prompt,
                                  backend = c("lrp", "causal"),
                                  max_new_tokens = 128L,
                                  temperature = 0.3,
                                  top_k = 5L,
                                  rep_penalty = 1.2,
                                  max_seq_len = 512L,
                                  on_token = NULL,
                                  on_done = NULL) {
  backend <- match.arg(backend)
  model$eval()
  dev <- model$tok_emb$weight$device
  vocab_size <- model$tok_emb$weight$size(1L)

  clean_p <- tokenizer$clean_text_internal(prompt)
  raw_ids <- as.integer(tokenizers.bpe::bpe_encode(tokenizer$model, x = clean_p, type = "ids")[[1]]) + 1L
  eos_val <- if (!is.null(tokenizer$eos_idx)) tokenizer$eos_idx else 4L

  state <- new.env(parent = emptyenv())
  state$current_tokens <- c(tokenizer$bos_idx, raw_ids)
  state$step <- 0L
  state$first_visible <- TRUE

  step_fn <- function() {
    if (state$step >= max_new_tokens) {
      if (!is.null(on_done)) on_done()
      return(invisible(NULL))
    }

    ctx_tokens <- tail(state$current_tokens, max_seq_len)
    x_tensor <- torch_tensor(matrix(ctx_tokens, nrow = 1L), dtype = torch_long(), device = dev)

    with_no_grad({
      out <- model(list(x = x_tensor, y = NULL))
      pos <- length(ctx_tokens)
      logits <- if (backend == "lrp" && !is.null(out$pred)) {
        last_pred <- out$pred[1L, pos, ]$unsqueeze(1L)
        torch_matmul(last_pred, model$tok_emb$weight$t())$squeeze(1L)
      } else {
        out$logits[1L, pos, ]$clone()
      }

      logits <- logits / max(temperature, 1e-4)

      if (rep_penalty != 1.0) {
        for (pid in unique(state$current_tokens)) {
          val <- as.numeric(logits[pid]$item())
          logits[pid] <- if (val < 0) val * rep_penalty else val / rep_penalty
        }
      }

      if (top_k > 0L && top_k < vocab_size) {
        kth_val <- torch_topk(logits, k = top_k)[[1]][top_k]
        logits <- torch_where(logits < kth_val, torch_tensor(-Inf, device = dev), logits)
      }

      probs <- nnf_softmax(logits, dim = -1L)
      next_tok <- as.integer(torch_multinomial(probs, num_samples = 1L)$item())
    })

    if (next_tok == eos_val) {
      if (!is.null(on_done)) on_done()
      return(invisible(NULL))
    }

    if (!is.null(on_token)) {
      tok_txt <- tokenizer$decode(next_tok)
      vis_txt <- filter_ghost_punct(tok_txt, state)
      if (nchar(vis_txt) > 0L) on_token(vis_txt)
    }

    # 无论首词是否过滤前导标点，原始 next_tok 必须原封不动入栈以维持自回归对齐
    state$current_tokens <- c(state$current_tokens, next_tok)
    state$step <- state$step + 1L
    later::later(step_fn, 0.001)
  }

  later::later(step_fn, 0.001)
  invisible(state)
}

#' 4. 构造 httpuv HTTP + WebSocket 复合应用（含并发互斥锁与 SFT 数据飞轮日志）
build_httpuv_app <- function(model, tokenizer,
                                    backend = "lrp",
                                    max_seq_len = 512L,
                                    html_path = NULL,
                                    log_jsonl_path = NULL) {
  srv_state <- new.env(parent = emptyenv())
  srv_state$busy <- FALSE

  list(
    call = function(req) {
      if (identical(req$PATH_INFO, "/") && identical(req$REQUEST_METHOD, "GET")) {
        if (!is.null(html_path) && file.exists(html_path)) {
          raw_html <- readBin(html_path, what = "raw", n = file.info(html_path)$size)
          return(list(
            status = 200L,
            headers = list("Content-Type" = "text/html; charset=utf-8"),
            body = rawToChar(raw_html)
          ))
        }
        return(list(
          status = 200L,
          headers = list("Content-Type" = "text/html; charset=utf-8"),
          body = "<!doctype html><html><body><h3>R torch LLM Demo</h3></body></html>"
        ))
      }
      if (identical(req$PATH_INFO, "/favicon.ico")) {
        return(list(status = 204L, headers = list(), body = ""))
      }
      list(status = 404L, headers = list("Content-Type" = "text/plain"), body = "Not Found")
    },

    onWSOpen = function(ws) {
      client_ip <- tryCatch(ws$request$REMOTE_ADDR, error = function(e) "UNKNOWN")
      ws$onMessage(function(binary, message) {
        if (isTRUE(srv_state$busy)) {
          ws$send("[[ERROR]]服务器正忙，请稍后再试。")
          return()
        }
        tryCatch({
          msg <- jsonlite::fromJSON(message)
          prompt <- ensure_prompt_punctuation(msg$prompt)
          if (!nzchar(prompt)) return()

          srv_state$busy <- TRUE
          full_buf <- character(0)

          generate_stream_async(
            model = model, tokenizer = tokenizer, prompt = prompt,
            backend = backend, max_seq_len = max_seq_len,
            on_token = function(tok) {
              ws$send(tok)
              full_buf <<- c(full_buf, tok)
            },
            on_done = function() {
              srv_state$busy <- FALSE
              ws$send("[[DONE]]")
              if (!is.null(log_jsonl_path)) {
                node <- list(
                  input = prompt,
                  output = trimws(paste0(full_buf, collapse = "")),
                  meta = list(timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
                              ip = client_ip, engine = backend)
                )
                cat(paste0(jsonlite::toJSON(node, auto_unbox = TRUE), "\n"),
                    file = log_jsonl_path, append = TRUE)
              }
              gc(verbose = FALSE)
            }
          )
        }, error = function(e) {
          srv_state$busy <- FALSE
          ws$send(paste0("[[ERROR]]推理异常: ", conditionMessage(e)))
          gc(verbose = FALSE)
        })
      })
    }
  )
}

`%||%` <- function(a, b) if (is.null(a)) b else a

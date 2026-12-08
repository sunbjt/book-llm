# =====================================================================
# 第 7 章可运行 Toy 脚本：MoE 参数解剖 + 负载均衡辅助损失防坍塌对照实验
# 运行方式：
#   Rscript scripts/toy_ch07_moe.R
# =====================================================================

source("R/config.R")
source("R/count_parameters.R")
source("R/moe_model.R")

torch_manual_seed(42)

# 1. Full 规格下 MoE 模型参数统计（对齐 stat-llm-lab/moe 配置）
full_hp <- get_lab_hparams("full")
m_moe_full <- MoELM(
  vocab_size = full_hp$vocab_size, dim = full_hp$dim, n_layers = full_hp$n_layers,
  n_heads = full_hp$n_heads, max_seq_len = full_hp$seq_len,
  n_kv_heads = 2L, num_experts = 4L, top_k = 1L, aux_coef = 0.01, multiple_of = 64L
)
cat("=== Full 规格 MoE 模型 (4 路由专家 + 1 共享专家, GQA n_kv=2) ===\n")
count_parameters(m_moe_full)

# 2. 对照实验：aux_coef = 0 (无负载均衡) vs aux_coef = 0.2 (强负载均衡)
# 人为给路由器施加轻微初始偏置，模拟早期"马太效应"路由倾斜
make_biased_toy_moe <- function(aux_coef) {
  torch_manual_seed(7)
  m <- MoELM(
    vocab_size = 128L, dim = 48L, n_layers = 2L, n_heads = 4L,
    max_seq_len = 32L, n_kv_heads = 2L, num_experts = 4L, top_k = 1L,
    aux_coef = aux_coef, multiple_of = 16L
  )
  invisible(with_no_grad({
    for (i in seq_along(m$layers)) {
      # 人为让第 1 列路由权重略大，触发初始分配不均
      m$layers[[i]]$moe$router$weight[1, ]$add_(0.35)
    }
  }))
  m
}

x_toy <- torch_randint(1L, 128L, size = c(8L, 24L), dtype = torch_long())
y_toy <- torch_randint(1L, 128L, size = c(8L, 24L), dtype = torch_long())

run_moe_probe <- function(aux_coef, steps = 40L) {
  m <- make_biased_toy_moe(aux_coef)
  opt <- optim_adamw(m$parameters, lr = 8e-3)
  for (s in seq_len(steps)) {
    m$train()
    opt$zero_grad()
    out <- m(list(x = x_toy, y = y_toy))
    out$loss$backward()
    opt$step()
  }
  diagnose_moe_balance(m, x_toy)
}

cat("\n=== 实验 A：关闭辅助损失 (aux_coef = 0.0) 的路由分布 ===\n")
df_no_aux <- run_moe_probe(0.0)
print(df_no_aux)

cat("\n=== 实验 B：开启辅助损失 (aux_coef = 0.2) 的路由分布 ===\n")
df_with_aux <- run_moe_probe(0.2)
print(df_with_aux)

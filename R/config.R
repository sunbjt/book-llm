# =====================================================================
# 教学主干配置：跨平台硬件检测、默认超参数与预设切换（Toy / Full）
# 原仓库对应：stat-llm-lab/config.R
# =====================================================================

library(torch)

#' 检测当前最优计算设备并设置线程参数
#'
#' @param cpu_threads CPU 线程数（生产服务建议限制为 2，本地实验默认 4）
#' @return list(mode, device)
detect_lab_env <- function(cpu_threads = 4L) {
  sysname <- Sys.info()[["sysname"]]

  if (sysname == "Linux" && cuda_is_available()) {
    Sys.setenv(OMP_NUM_THREADS = as.character(cpu_threads))
    return(list(mode = "cuda", device = torch_device("cuda")))
  }

  if (sysname == "Darwin" && backends_mps_is_available()) {
    Sys.setenv(OMP_NUM_THREADS = as.character(cpu_threads))
    return(list(mode = "mps", device = torch_device("mps")))
  }

  Sys.setenv(OMP_NUM_THREADS = as.character(cpu_threads))
  list(mode = "cpu", device = torch_device("cpu"))
}

#' 获取模型与训练超参数预设
#'
#' @param preset "full" 对应 stat-llm-lab 全量实验基准（~15M 参数）；
#'               "toy"  对应本地 CPU 分钟级教学验证配置
get_lab_hparams <- function(preset = c("toy", "full")) {
  preset <- match.arg(preset)

  if (preset == "full") {
    return(list(
      preset     = "full",
      vocab_size = 2^14,   # 16384
      dim        = 320L,
      n_layers   = 8L,
      n_heads    = 8L,     # head_dim = 40
      seq_len    = 512L,
      batch_size = 64L
    ))
  }

  list(
    preset     = "toy",
    vocab_size = 512L,
    dim        = 64L,
    n_layers   = 2L,
    n_heads    = 4L,       # head_dim = 16
    seq_len    = 32L,
    batch_size = 4L
  )
}

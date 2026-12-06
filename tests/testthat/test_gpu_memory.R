# auto_device() with device = "auto" on a computer with a GPU: the free GPU
# memory is read in MB and compared with the size of the 32-bit weights.

# A torch stand-in for auto_device(): CUDA is available on `n_gpu` devices
fake_torch <- function(n_gpu = 1L) {
  function(module, ...) {
    list(cuda = list(is_available = function() TRUE, device_count = function() n_gpu))
  }
}

test_that("get_gpu_memory reads a byte count above 2^31 - 1", {
  skip_on_cran()
  # py_eval() would build the default Python stack; run this only in a prepared environment
  skip_if(!nzchar(Sys.getenv("TRANSFOREMOTION_PYTHON")), "TRANSFOREMOTION_PYTHON is not set")
  # torch.cuda.mem_get_info() returns (free, total) in bytes as Python ints.
  # reticulate converts a Python int to a 32-bit R integer, so 7500000000
  # arrived in R as -1089934592 (-1 on Windows)
  torch <- reticulate::py_eval(paste0(
    "__import__('types').SimpleNamespace(cuda = __import__('types').SimpleNamespace(",
    "mem_get_info = lambda device: (7500000000, 8546484224)))"
  ))
  expect_equal(get_gpu_memory(torch, device_no = 0), 7500000000 / 1048576)
})

test_that("get_gpu_memory reads the total memory when the free memory cannot be read", {
  skip_on_cran()
  skip_if(!nzchar(Sys.getenv("TRANSFOREMOTION_PYTHON")), "TRANSFOREMOTION_PYTHON is not set")
  # mem_get_info() raises, and get_device_properties() prints as PyTorch's does
  torch <- reticulate::py_eval(paste0(
    "__import__('types').SimpleNamespace(cuda = __import__('types').SimpleNamespace(",
    "mem_get_info = lambda device: (_ for _ in ()).throw(RuntimeError('not available')), ",
    "get_device_properties = lambda device: type('_CudaDeviceProperties', (), {'__repr__': lambda self: ",
    "\"_CudaDeviceProperties(name='NVIDIA A30', major=8, minor=0, total_memory=24576MB, multi_processor_count=56)\"})()))"
  ))
  expect_equal(get_gpu_memory(torch, device_no = 0), 24576)
})

test_that("auto_device uses a single GPU only when the 32-bit weights fit", {
  free <- 7000
  local_mocked_bindings(ensure_te_py_env = function(...) invisible(TRUE),
                        get_gpu_memory = function(...) free,
                        get_cpu_memory = function() 20000)
  local_mocked_bindings(import = fake_torch(1L), .package = "reticulate")
  # TinyLLAMA: 2640 MB in 16-bit, about 6072 MB to load in 32-bit
  expect_equal(auto_device("auto", "tinyllama", verbose = FALSE), "cuda:0")
  # Qwen2.5-3B: about 14260 MB. 7000 MB is more than its 16-bit size (6200 MB)
  # but not enough for the 32-bit weights that are loaded
  expect_equal(auto_device("auto", "qwen2.5-3b", verbose = FALSE), "cpu")
  free <- 15000
  expect_equal(auto_device("auto", "qwen2.5-3b", verbose = FALSE), "cuda:0")
  free <- 5000
  expect_equal(auto_device("auto", "tinyllama", verbose = FALSE), "cpu")
  # Free memory that cannot be read: the CPU, not an error
  free <- NA_real_
  expect_equal(auto_device("auto", "tinyllama", verbose = FALSE), "cpu")
})

test_that("auto_device says why a computer with a GPU loads the model on the CPU", {
  local_mocked_bindings(ensure_te_py_env = function(...) invisible(TRUE),
                        get_gpu_memory = function(...) 5346.4,
                        get_cpu_memory = function() 20000)
  local_mocked_bindings(import = fake_torch(1L), .package = "reticulate")
  expect_message(
    expect_message(auto_device("auto", "tinyllama"),
                   "The GPU has 5346MB of free memory and the LLM needs about 6072MB in 32-bit"),
    "Using device: cpu"
  )
  expect_silent(auto_device("auto", "tinyllama", verbose = FALSE))
})

test_that("auto_device says so when the free GPU memory cannot be read", {
  local_mocked_bindings(ensure_te_py_env = function(...) invisible(TRUE),
                        get_gpu_memory = function(...) NA_real_,
                        get_cpu_memory = function() 20000)
  local_mocked_bindings(import = fake_torch(1L), .package = "reticulate")
  expect_message(
    expect_message(auto_device("auto", "tinyllama"),
                   "The free memory of the GPU could not be read and the LLM needs about 6072MB"),
    "Using device: cpu"
  )
})

test_that("a GPU that is too small does not skip the CPU memory check", {
  local_mocked_bindings(ensure_te_py_env = function(...) invisible(TRUE),
                        get_gpu_memory = function(...) 8000,
                        get_cpu_memory = function() 13000)
  local_mocked_bindings(import = fake_torch(1L), .package = "reticulate")
  expect_error(auto_device("auto", "qwen2.5-3b", verbose = FALSE),
               "about 14260MB.*13000MB available")
})

test_that("auto_device spreads the model over several GPUs when the first is too small", {
  free <- c(7000, 7000)
  local_mocked_bindings(ensure_te_py_env = function(...) invisible(TRUE),
                        get_gpu_memory = function(torch, device_no) free[device_no + 1])
  local_mocked_bindings(import = fake_torch(2L), .package = "reticulate")
  expect_equal(auto_device("auto", "tinyllama", verbose = FALSE), "cuda:0")
  expect_equal(auto_device("auto", "qwen2.5-3b", verbose = FALSE), "auto")
})

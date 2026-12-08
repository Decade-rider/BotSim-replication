# BotSim 的 C++ CPU 内核

Python 入口保存在 `scripts/`。正式续跑、随机放置实验和性能测试均从项目根目录下的 `build/native/` 加载 DLL。三个入口都支持用 `--kernel-dir` 指定其他构建目录。

| 用途 | 源文件 | 加载的 DLL |
|---|---|---|
| 单线程 | `native/native_ticks.cpp` | `native_ticks.dll` |
| 优化后的多线程 | `native/native_parallel.cpp` | `native_parallel_opt.dll` |
| 参考多线程实现（采用相同的纠错规则） | `native/native_parallel_reference.cpp` | `native_parallel.dll` |

### 重新编译

在安装了 MSVC C++ 工具的 Visual Studio 2022 **x64 Native Tools Command Prompt** 中切换到项目根目录，运行：

```bat
native\build.cmd
```

默认输出到 `build/native/`。如需使用其他目录，向构建命令传入目录参数，并在 Python 入口用 `--kernel-dir` 指向该目录。优化内核使用 AVX2 和 OpenMP。三个内核均采用当前的纠错规则。

当前批次保留了逐 tick 核对记录。[内核核验数据](../outputs/runs/20261208_ic_correction/kernel_checks.json)

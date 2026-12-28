简单的LLM推理加速器

# 系统架构

共7层：

- 应用接口：cli, chat interface
- 推理引擎层：Generation，prefill，decode，sampling
- 模型层：Transformer，Qwen，Llama，Model Config
- 算子层：MatMul，RMSNorm，RoPE，Att，Softmax，SwiGLU【future: maybe... https://github.com/Zitaline/fun-cuda-kernel 】
- 设备抽象层：Device，CPU/CUDA Backend
- 内存管理层：Buffer，Allocator(double link+free link & buddy allocator)，Memory Pool，Tensor
- 基础设施层：DataType，Status，Logger，ThreadPool，Utils

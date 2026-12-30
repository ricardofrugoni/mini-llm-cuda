# mini-llm-cuda

[English](#english)

Inferência do [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), um LLM em português com arquitetura Llama, escrita em C++ e CUDA, sem PyTorch.

## Como executar

1. Abra `notebooks/mini_llm_cuda.ipynb` no Kaggle ou no Colab.
2. Escolha uma GPU T4 e ligue a internet.
3. Execute todas as células.
4. Para gerar outro texto, troque `PROMPT` na seção 4 e execute só essa célula.

O notebook baixa este repositório e compila o código com:

```
nvcc -std=c++17 -O3 -arch=sm_75 src/*.cpp src/*.cu -lcublas -o mini_llm
```

## Exemplo

Entrada: `A floresta da Amazônia é conhecida por sua`

Saída, com temperatura 0 e penalidade de repetição 1,2:

> A floresta da Amazônia é conhecida por sua biodiversidade e seu papel na manutenção do equilíbrio ecológico. No entanto, a perda de florestas pode ter impactos negativos significativos no meio ambiente, nos ecossistemas locais e nas comunidades indígenas.

## Como funciona

| Etapa | Arquivo | O que faz |
|---|---|---|
| 1. Conversão | `notebooks/mini_llm_cuda.ipynb` | Lê o `safetensors` com NumPy, converte `bfloat16` em `float32`, reordena Q e K para o RoPE e grava pesos e vocabulário em binário. |
| 2. Leitura | `checkpoint.h`, `tokenizer.h` | Carrega os pesos e converte texto em tokens (BPE). |
| 3. Transformer em CPU | `transformer.h`, `matvec.h` | Versão de referência. Executa as 12 camadas: RMSNorm, atenção com RoPE e KV cache, e SwiGLU. |
| 4. Multiplicação na GPU | `device_matvec.cu`, `cuda_matvec.cu` | Multiplica por um dos três kernels próprios ou pelo `cublasSgemv`. Na versão que só acelera a multiplicação, copia os vetores 85 vezes por token. |
| 5. Modelo na GPU | `cuda_transformer.cu` | Executa todas as operações em kernels CUDA e mantém os vetores e o KV cache na GPU. Só os logits voltam para a CPU. |
| 6. Escolha do token | `sampler.h` | Aplica penalidade de repetição, temperatura e top-p aos logits. |
| 7. Programa | `main.cpp`, `benchmark.cu` | Modos `gerar`, `validar` (compara os logits com os da CPU; erro máximo de 0,01) e `medir` (banda de memória de cada kernel). |

O caminho de um token:

```
token -> embedding -> 12x [atenção -> SwiGLU] -> RMSNorm -> logits -> próximo token
```

## Desempenho

Tesla T4 no Kaggle, mediana de três execuções de 100 passos.

| Backend | tokens/s |
|---|---|
| CPU (um núcleo) | 6 |
| Só a multiplicação na GPU, `ingenuo` | 45 |
| Só a multiplicação na GPU, cuBLAS | 172 |
| Modelo inteiro na GPU, `ingenuo` | 52 |
| Modelo inteiro na GPU, `warp` | **368** |
| Modelo inteiro na GPU, `vetorizado` | **368** |
| Modelo inteiro na GPU, cuBLAS | 339 |

### Kernel matriz-vetor

A multiplicação lê cada peso uma única vez, então a velocidade depende da banda de memória. O máximo teórico da T4 é 320 GB/s.

| Kernel | Como lê a matriz | GB/s |
|---|---|---|
| `ingenuo` | Uma thread por linha; threads vizinhas leem em saltos | 16 a 89 |
| `warp` | 32 threads por linha; leem 32 valores vizinhos e somam com `__shfl_down_sync` | 215 a 266 |
| `vetorizado` | Igual ao `warp`, com quatro valores por thread (`float4`) | 184 a 270 |
| cuBLAS | `cublasSgemv` | 168 a 253 |

A faixa vai da menor à maior velocidade entre os quatro formatos de matriz do modelo.

Erro máximo nos logits contra a CPU, em 64 passos: 0,0005.

## Estado

- [x] Modelo completo em CPU
- [x] Matriz-vetor em GPU: kernel próprio e cuBLAS
- [x] Texto do usuário e amostragem
- [x] Todo o modelo na GPU, sem cópias intermediárias
- [x] Kernel matriz-vetor otimizado

Próxima versão: treinar o Tucano-160m para responder perguntas e comparar as saídas antes e depois.

## Limitações

O Tucano-160m é um modelo base: ele continua o texto, mas não responde perguntas. Também pode repetir frases e inventar fatos.

## English

Inference for [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), a Portuguese LLM with Llama architecture, written in C++ and CUDA, without PyTorch.

**Run:** open `notebooks/mini_llm_cuda.ipynb` in Kaggle or Colab, select a T4 GPU, enable internet access and run all cells. To generate other text, change `PROMPT` (in Portuguese) in section 4 and run that cell. The notebook clones this repository and compiles `src/`.

| Step | File | What it does |
|---|---|---|
| 1. Conversion | `notebooks/mini_llm_cuda.ipynb` | Reads `safetensors` with NumPy, converts `bfloat16` to `float32`, reorders Q and K for RoPE and writes weights and vocabulary as binary files. |
| 2. Loading | `checkpoint.h`, `tokenizer.h` | Loads the weights and converts text to tokens (BPE). |
| 3. CPU Transformer | `transformer.h`, `matvec.h` | Reference version. Runs the 12 layers: RMSNorm, attention with RoPE and KV cache, and SwiGLU. |
| 4. GPU multiplication | `device_matvec.cu`, `cuda_matvec.cu` | Multiplies with one of three custom kernels or `cublasSgemv`. The version that only accelerates multiplication copies the vectors 85 times per token. |
| 5. GPU model | `cuda_transformer.cu` | Runs every operation in CUDA kernels and keeps the vectors and the KV cache on the GPU. Only the logits return to the CPU. |
| 6. Token choice | `sampler.h` | Applies repetition penalty, temperature and top-p to the logits. |
| 7. Program | `main.cpp`, `benchmark.cu` | Modes `gerar` (generate), `validar` (compares logits with the CPU; maximum error of 0.01) and `medir` (memory bandwidth of each kernel). |

**Performance:** Tesla T4 on Kaggle, median of three 100-step runs.

| Backend | tokens/s |
|---|---|
| CPU (one core) | 6 |
| Multiplication only on GPU, `ingenuo` | 45 |
| Multiplication only on GPU, cuBLAS | 172 |
| Whole model on GPU, `ingenuo` | 52 |
| Whole model on GPU, `warp` | **368** |
| Whole model on GPU, `vetorizado` | **368** |
| Whole model on GPU, cuBLAS | 339 |

**Matrix-vector kernel:** the multiplication reads each weight once, so speed depends on memory bandwidth. The theoretical maximum of the T4 is 320 GB/s. Each range covers the four matrix shapes in the model.

| Kernel | How it reads the matrix | GB/s |
|---|---|---|
| `ingenuo` (naive) | One thread per row; neighboring threads read with large strides | 16 to 89 |
| `warp` | 32 threads per row; they read 32 adjacent values and sum with `__shfl_down_sync` | 215 to 266 |
| `vetorizado` (vectorized) | Same as `warp`, with four values per thread (`float4`) | 184 to 270 |
| cuBLAS | `cublasSgemv` | 168 to 253 |

Maximum logit error against the CPU over 64 steps: 0.0005.

**Next version:** train Tucano-160m to answer questions and compare the output before and after.

**Limitations:** Tucano-160m is a base model: it continues text but does not answer questions. It may also repeat itself and make up facts.

## Créditos / Credits

- Modelo / model: [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), TucanoBR (Apache 2.0).
- Formato dos pesos / weight format: [llama2.c](https://github.com/karpathy/llama2.c), Andrej Karpathy (MIT).

## Licença / License

[MIT](LICENSE)

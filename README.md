# mini-llm-cuda

[English](#english)

Inferência do [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), um LLM em português com arquitetura Llama, escrita em C++ e CUDA, sem PyTorch.

## Como executar

1. Abra `notebooks/mini_llm_cuda.ipynb` no Kaggle ou no Colab.
2. Escolha uma GPU T4 e ligue a internet.
3. Execute todas as células.
4. Para gerar outro texto, troque `PROMPT` na seção 8 e execute só essa célula.

## Como funciona

| Seção | O que faz |
|---|---|
| 1. Conversão | Lê o `safetensors` com NumPy, converte `bfloat16` em `float32`, reordena Q e K para o RoPE e grava pesos e vocabulário em binário. |
| 2. Transformer em CPU | Versão de referência. Executa as 12 camadas: RMSNorm, atenção com RoPE e KV cache, e SwiGLU. A multiplicação matriz-vetor é uma interface (`MatVec`), então trocar de backend não muda o modelo. |
| 3. Multiplicação na GPU | Envia os pesos à GPU uma única vez e multiplica por um dos três kernels próprios ou pelo `cublasSgemv`. Copia os vetores em cada uma das 85 multiplicações por token. |
| 4. Modelo na GPU | Executa todas as operações em kernels CUDA e mantém os vetores e o KV cache na GPU. Só os logits voltam para a CPU. |
| 5. Escolha do token | Aplica penalidade de repetição, temperatura e top-p aos logits. |
| 6. Programa | Converte o texto em tokens (BPE) e gera um token por vez, usando cada saída como próxima entrada. Também mede a banda de memória de cada kernel. |
| 7. Validação | Compara todos os logits da GPU com os da CPU. O erro máximo aceito é 0,01. |
| 8. Geração | Um teste de saída fixa e uma célula para o seu texto. |
| 9. Desempenho | Mede tokens por segundo em todas as versões e GB/s em cada kernel. |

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
- [ ] Respostas a perguntas, com um modelo treinado para seguir instruções

## Limitações

O Tucano-160m é um modelo base: ele continua o texto, mas não responde perguntas. Também pode repetir frases e inventar fatos. Uma fase posterior vai usar um modelo treinado para seguir instruções.

## English

Inference for [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), a Portuguese LLM with Llama architecture, written in C++ and CUDA, without PyTorch.

**Run:** open `notebooks/mini_llm_cuda.ipynb` in Kaggle or Colab, select a T4 GPU, enable internet access and run all cells. To generate other text, change `PROMPT` (in Portuguese) in section 8 and run that cell.

| Section | What it does |
|---|---|
| 1. Conversion | Reads `safetensors` with NumPy, converts `bfloat16` to `float32`, reorders Q and K for RoPE and writes weights and vocabulary as binary files. |
| 2. CPU Transformer | Reference version. Runs the 12 layers: RMSNorm, attention with RoPE and KV cache, and SwiGLU. Matrix-vector multiplication is an interface (`MatVec`), so changing the backend does not change the model. |
| 3. GPU multiplication | Uploads the weights once and multiplies with one of three custom kernels or `cublasSgemv`. Copies the vectors in each of the 85 multiplications per token. |
| 4. GPU model | Runs every operation in CUDA kernels and keeps the vectors and the KV cache on the GPU. Only the logits return to the CPU. |
| 5. Token choice | Applies repetition penalty, temperature and top-p to the logits. |
| 6. Program | Converts text to tokens (BPE) and generates one token at a time, feeding each output back as input. Also measures the memory bandwidth of each kernel. |
| 7. Validation | Compares all GPU logits with the CPU. The maximum accepted error is 0.01. |
| 8. Generation | A fixed-output test and a cell for your own text. |
| 9. Performance | Measures tokens per second for every version and GB/s for each kernel. |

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

**Next:** answer questions with an instruction-tuned model.

**Limitations:** Tucano-160m is a base model: it continues text but does not answer questions. It may also repeat itself and make up facts.

## Créditos / Credits

- Modelo / model: [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), TucanoBR (Apache 2.0).
- Formato dos pesos / weight format: [llama2.c](https://github.com/karpathy/llama2.c), Andrej Karpathy (MIT).

## Licença / License

[MIT](LICENSE)

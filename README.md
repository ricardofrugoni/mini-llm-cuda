# mini-llm-cuda

[English](#english)

Inferência do [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), um LLM em português com arquitetura Llama, escrita em C++ e CUDA, sem PyTorch.

## Como executar

1. Abra `notebooks/mini_llm_cuda.ipynb` no Kaggle ou no Colab.
2. Escolha uma GPU T4 e ligue a internet.
3. Execute todas as células.
4. Para gerar outro texto, troque `PROMPT` na seção 7 e execute só essa célula.

## Como funciona

| Seção | O que faz |
|---|---|
| 1. Conversão | Lê o `safetensors` com NumPy, converte `bfloat16` em `float32`, reordena Q e K para o RoPE e grava pesos e vocabulário em binário. |
| 2. Transformer | Executa as 12 camadas: RMSNorm, atenção com RoPE e KV cache, e SwiGLU. A multiplicação matriz-vetor é uma interface (`MatVec`), então trocar de backend não muda o modelo. |
| 3. GPU | Envia os pesos à GPU uma única vez e multiplica por um kernel próprio (uma thread por linha) ou pelo `cublasSgemv`. |
| 4. Escolha do token | Aplica penalidade de repetição, temperatura e top-p aos logits. |
| 5. Programa | Converte o texto em tokens (BPE) e gera um token por vez, usando cada saída como próxima entrada. |
| 6. Validação | Compara todos os logits da GPU com os da CPU. O erro máximo aceito é 0,01. |
| 7. Geração | Um teste de saída fixa e uma célula para o seu texto. |
| 8. Desempenho | Mede tokens por segundo na CPU (um núcleo), no kernel próprio e no cuBLAS. |

O caminho de um token:

```
token -> embedding -> 12x [atenção -> SwiGLU] -> RMSNorm -> logits -> próximo token
```

## Desempenho

Tesla T4 no Kaggle, mediana de três execuções de 100 passos. Apenas a multiplicação matriz-vetor roda na GPU.

| Backend | tokens/s |
|---|---|
| CPU (um núcleo) | 5 |
| Kernel próprio | 44 |
| cuBLAS | 158 |

Erro máximo nos logits contra a CPU, em 64 passos: 0,00004 no kernel próprio e 0,0005 no cuBLAS.

## Estado

- [x] Modelo completo em CPU
- [x] Matriz-vetor em GPU: kernel próprio e cuBLAS
- [x] Texto do usuário e amostragem
- [ ] Todo o modelo na GPU, sem cópias intermediárias
- [ ] Kernel matriz-vetor otimizado
- [ ] Respostas a perguntas, com um modelo treinado para seguir instruções

## Limitações

O Tucano-160m é um modelo base: ele continua o texto, mas não responde perguntas. Também pode repetir frases e inventar fatos. Uma fase posterior vai usar um modelo treinado para seguir instruções.

## English

Inference for [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), a Portuguese LLM with Llama architecture, written in C++ and CUDA, without PyTorch.

**Run:** open `notebooks/mini_llm_cuda.ipynb` in Kaggle or Colab, select a T4 GPU, enable internet access and run all cells. To generate other text, change `PROMPT` (in Portuguese) in section 7 and run that cell.

| Section | What it does |
|---|---|
| 1. Conversion | Reads `safetensors` with NumPy, converts `bfloat16` to `float32`, reorders Q and K for RoPE and writes weights and vocabulary as binary files. |
| 2. Transformer | Runs the 12 layers: RMSNorm, attention with RoPE and KV cache, and SwiGLU. Matrix-vector multiplication is an interface (`MatVec`), so changing the backend does not change the model. |
| 3. GPU | Uploads the weights once and multiplies with a custom kernel (one thread per row) or `cublasSgemv`. |
| 4. Token choice | Applies repetition penalty, temperature and top-p to the logits. |
| 5. Program | Converts text to tokens (BPE) and generates one token at a time, feeding each output back as input. |
| 6. Validation | Compares all GPU logits with the CPU. The maximum accepted error is 0.01. |
| 7. Generation | A fixed-output test and a cell for your own text. |
| 8. Performance | Measures tokens per second on CPU (one core), the custom kernel and cuBLAS. |

**Performance:** Tesla T4 on Kaggle, median of three 100-step runs. Only matrix-vector multiplication runs on the GPU.

| Backend | tokens/s |
|---|---|
| CPU (one core) | 5 |
| Custom kernel | 44 |
| cuBLAS | 158 |

Maximum logit error against the CPU over 64 steps: 0.00004 for the custom kernel and 0.0005 for cuBLAS.

**Next:** move the whole model to the GPU, then optimize the matrix-vector kernel, then answer questions with an instruction-tuned model.

**Limitations:** Tucano-160m is a base model: it continues text but does not answer questions. It may also repeat itself and make up facts.

## Créditos / Credits

- Modelo / model: [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m), TucanoBR (Apache 2.0).
- Formato dos pesos / weight format: [llama2.c](https://github.com/karpathy/llama2.c), Andrej Karpathy (MIT).

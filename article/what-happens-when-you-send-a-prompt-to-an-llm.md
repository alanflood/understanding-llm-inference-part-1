# What Happens When You Send a Prompt to an LLM?

Large language models can seem almost magical when you first use them. You type a question into a box, press Enter, and a response starts appearing almost immediately.

But that simple interaction hides quite a lot of work.

An LLM does not retrieve a completed answer from somewhere inside the model. It generates a response one token at a time. Each new token is predicted from the original prompt and all the tokens generated so far.

There is also a lot happening before the first token appears. The request has to be validated, the prompt has to be tokenised, the tensors have to be moved to the execution device, and the model has to process the full prompt.

In this article, I want to follow one request through the main stages of that process:

1. the application receives and validates the request;
2. the tokenizer converts text into token IDs;
3. the model processes the complete prompt during **prefill**;
4. the output logits define scores for the next token;
5. a decoding strategy selects one token;
6. the model reuses its **KV cache** during autoregressive decoding;
7. text fragments are streamed back to the client;
8. the server records latency and throughput measurements.

The companion repository implements these stages with Python, FastAPI, PyTorch, Hugging Face Transformers, and a small decoder-only model. The objective is not to build a production inference platform. It is to make the inference path visible.

**GitHub repository:** [INSERT GITHUB REPOSITORY LINK]

---

## 1. The request begins outside the model

Suppose a user enters:

> Explain why the sky is blue in one sentence.

A client might send the following JSON:

```json
{
  "prompt": "Explain why the sky is blue in one sentence.",
  "max_new_tokens": 48,
  "temperature": 0.8,
  "top_k": 40,
  "seed": 7
}
```

Before the model is called, the inference service has some application work to do. It may check:

- whether the prompt is present;
- whether the request fits within the permitted context length;
- whether generation parameters are valid;
- whether the caller is authenticated and authorised;
- whether the service has enough capacity;
- which model and model version should receive the request;
- whether a usage or safety policy applies.

The model itself does none of this. These are responsibilities of the surrounding inference service.

The example API uses Pydantic to validate the request:

```python
class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0, le=2)
    top_k: int = Field(default=40, ge=0, le=500)
    seed: int = Field(default=7, ge=0)
```

A production platform would usually place other components in front of the model worker: an API gateway, authentication, rate limiting, admission control, routing, and scheduling. This distinction is important:

> The language model is one component inside an inference system. It is not the whole system.

---

## 2. Text becomes tokens

Neural networks operate on numbers rather than strings. The first model-specific transformation is therefore tokenisation.

```python
encoded = tokenizer(prompt, return_tensors="pt")
input_ids = encoded["input_ids"]
```

The result might look something like this:

```text
"Explain why the sky is blue in one sentence."
                         ↓
[18438, 1521, 262, 6766, 318, 4171, 287, 530, 6827, 13]
```

Those token IDs are only illustrative. The exact sequence depends on the tokenizer and its vocabulary.

A token is not necessarily a word. It may be:

- a complete common word;
- part of a longer word;
- punctuation;
- whitespace combined with text;
- a byte-level fragment;
- a special control symbol.

Each token ID indexes a learned embedding vector. For a prompt containing `n` tokens and a model hidden width of `d`, the initial representation can be thought of as a matrix:

$$
X \in \mathbb{R}^{n \times d}
$$

Each row corresponds to one token position. The model also receives positional information, allowing it to distinguish sequences containing the same tokens in a different order.

The companion script prints the token IDs and their decoded fragments:

```python
encoded = runtime.tokenizer(args.prompt, return_tensors="pt")
ids = encoded["input_ids"][0].tolist()

for index, token_id in enumerate(ids):
    piece = runtime.tokenizer.decode(
        [token_id],
        clean_up_tokenization_spaces=False,
    )
    print(index, token_id, repr(piece))
```

Run it with:

```bash
python scripts/inspect_prompt.py \
  --prompt "Explain why the sky is blue in one sentence."
```

The output makes one important point clear: the model sees a sequence of vocabulary IDs, not the original sentence in the way a human sees it.

---

## 3. Tensors and weights must be placed on an execution device

The tokenizer returns tensors. Those tensors must be placed on the same execution device as the model:

```python
input_ids = encoded["input_ids"].to(device)
attention_mask = encoded["attention_mask"].to(device)
```

The device might be:

- a CPU;
- an Apple GPU through MPS;
- one CUDA GPU;
- several GPUs using model parallelism;
- another accelerator.

The model weights must also be resident on, or accessible to, the execution device. This is why memory is one of the central constraints in inference engineering. Model weights are only part of the footprint. The system may also need memory for temporary activations, runtime workspaces, the KV cache, and many concurrent requests.

Data type matters. A parameter represented with 32 bits occupies twice the storage of one represented with 16 bits. Quantised formats may reduce memory and bandwidth further, although they create accuracy, kernel-support, and hardware trade-offs.

The example selects a device automatically:

```python
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
```

That convenience should not be confused with a controlled benchmark. CPU, MPS, and CUDA results are not directly comparable without controlling hardware, model, software versions, warm-up, and measurement method.

---

## 4. Prefill processes the complete prompt

The first major model operation is usually called **prefill** or **prompt processing**.

During prefill, the decoder-only transformer processes all prompt tokens. Causal masking prevents a position from attending to future positions, but the prompt positions can still be processed in parallel within the forward pass.

The companion code performs one model call for the complete prompt:

```python
with torch.inference_mode():
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )
```

Two outputs matter here:

```python
logits = output.logits
past_key_values = output.past_key_values
```

### Logits

For every sequence position, the model produces one raw score for each token in its vocabulary. These scores are called **logits**.

For a batch size `B`, sequence length `N`, and vocabulary size `V`, the shape is broadly:

$$
[B, N, V]
$$

To choose the token immediately after the prompt, only the final position is required:

```python
next_token_logits = output.logits[:, -1, :]
```

### The KV cache

Every self-attention layer derives key and value representations from the sequence. During autoregressive generation, earlier tokens do not change. Recomputing their keys and values for every newly generated token would repeat a large amount of work.

With caching enabled, the model returns those earlier key and value tensors:

```python
past_key_values = output.past_key_values
```

The cache accelerates decoding, but it consumes memory. Its size grows with sequence length and depends on model architecture, layer count, attention-head configuration, batch size, and cache data type.

For now, the essential idea is:

> Prefill reads the prompt once and creates reusable attention state for subsequent token generation.

---

## 5. The model produces scores, not a finished answer

The final-position logits do not constitute a word or sentence. A decoding rule must turn them into one token choice.

Softmax converts logits `z` into probabilities:

$$
P(i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

The server then applies a generation strategy.

### Greedy decoding

Greedy decoding always selects the largest logit:

```python
next_token = torch.argmax(logits, dim=-1, keepdim=True)
```

This is deterministic, but repeatedly making the locally most likely choice does not always produce the most natural continuation.

### Temperature

Temperature rescales logits before softmax:

```python
scaled = logits / temperature
```

A lower positive temperature sharpens the distribution. A higher temperature flattens it, giving lower-ranked candidates more probability mass. Temperature changes the sampling distribution; it does not change the model's learned knowledge.

### Top-k sampling

Top-k sampling removes all but the `k` highest-scoring candidates:

```python
cutoff = torch.topk(scaled, k=k, dim=-1).values[..., -1, None]
scaled = torch.where(scaled < cutoff, float("-inf"), scaled)
probabilities = torch.softmax(scaled, dim=-1)
next_token = torch.multinomial(probabilities, num_samples=1)
```

Other strategies include top-p sampling, repetition penalties, stop sequences, constrained decoding, beam search, and speculative decoding.

This distinction is important:

> Generation combines model computation with a decoding policy.

The same logits can produce different continuations under different sampling parameters.

---

## 6. The first output token becomes available

After selection, the integer ID is converted back into a text fragment:

```python
token_id = int(next_token.item())
text = tokenizer.decode(
    [token_id],
    clean_up_tokenization_spaces=False,
)
```

At this point, the server has generated the first visible part of the answer.

The delay between request arrival and first visible output is commonly called **time to first token**, or TTFT. In a real system it can include:

- network transit;
- API gateway processing;
- authentication and validation;
- queueing;
- request scheduling;
- tokenisation;
- host-to-device transfer;
- prefill;
- token selection;
- detokenisation;
- initial streaming overhead.

The local example measures only part of that journey, mainly prefill and first-token sampling. It is useful for learning, but it is not a production end-to-end TTFT measurement.

TTFT matters because it strongly influences perceived responsiveness. A model may have high steady-state token throughput but still feel slow if the user waits several seconds before anything appears.

---

## 7. Decode extends the sequence one token at a time

After the first token, generation enters the **decode** phase.

The newly selected token is passed back to the model together with the KV cache:

```python
with torch.inference_mode():
    output = model(
        input_ids=next_token,
        past_key_values=past_key_values,
        use_cache=True,
    )
```

The full prompt is not passed again. The model receives:

- the new token;
- cached keys and values representing the preceding sequence.

It returns:

- logits for the following token;
- an updated cache that includes the new sequence position.

The server repeats this loop:

```text
select token
    ↓
stream token text
    ↓
run model for that token with the KV cache
    ↓
receive the next logits and updated cache
    ↓
select another token
    ↓
repeat
```

This is autoregressive generation. Every token becomes part of the context used to predict the next one.

Generation stops when a condition is met, such as:

- the model emits an end-of-sequence token;
- the maximum output length is reached;
- a stop sequence is matched;
- the client cancels;
- a time or resource limit is exceeded;
- another policy component interrupts generation.

---

## 8. Prefill and decode create different systems problems

Prefill and decode use the same model, but their workloads differ.

### Prefill

Prefill processes many prompt tokens together. It exposes parallel computation and is often comparatively compute-intensive. Increasing prompt length normally increases prefill work and can increase TTFT.

### Decode

Decode generally advances an active sequence by one token per iteration. It repeatedly accesses model weights and KV-cache state for a small amount of new work. At low batch sizes, hardware may be poorly utilised and performance may be constrained by memory movement.

This difference explains why a production inference server does not simply call `model.generate()` independently for every user and hope for efficient hardware use. A server schedules work across requests, combines compatible operations, and manages cache memory.

A useful mental model is:

```text
Prefill: process the prompt and create reusable state.
Decode: extend the sequence one token at a time using that state.
```

Later topics such as continuous batching, PagedAttention, chunked prefill, and speculative decoding are easier to understand once this boundary is clear.

---

## 9. Tokens are streamed before the response is complete

The service does not need to wait for the entire continuation. It can transmit each decoded fragment as it becomes available.

The example uses Server-Sent Events:

```python
def sse(event: str, data: dict[str, object]) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )
```

Each token becomes an event:

```python
yield sse("token", {
    "token_id": token.token_id,
    "text": token.text,
    "position": token.position,
    "elapsed_ms": round(token.elapsed_ms, 3),
})
```

FastAPI keeps the HTTP response open:

```python
return StreamingResponse(
    stream(),
    media_type="text/event-stream",
    headers={"Cache-Control": "no-cache"},
)
```

The client prints fragments immediately:

```python
if event == "token":
    print(data["text"], end="", flush=True)
```

Streaming improves perceived responsiveness because reading can begin before generation finishes. It also introduces engineering issues:

- tokens need not align with words;
- Unicode boundaries need care;
- proxies may buffer small writes;
- clients may disconnect;
- cancellation should propagate to the worker;
- moderation may need to operate incrementally;
- slow clients must not consume unbounded server resources.

The project demonstrates the transport mechanism without attempting to solve all of these production concerns.

---

## 10. What should an inference system measure?

Total response time alone does not explain system behaviour.

### Prompt tokens

Input length influences prefill work and cache allocation.

### Generated tokens

Output length determines the number of decode iterations.

### Time to first token

TTFT captures the delay before output begins.

### Inter-token latency

Inter-token latency measures the delay between subsequent output tokens. It influences how smoothly text appears.

### Tokens per second

Output throughput can be expressed as tokens per second. The scope must be stated: per request, per model replica, per accelerator, or across the service.

In this project, `decode_tokens_per_second` is an estimate of steady-state decode throughput. It is calculated from the later decode steps rather than from the complete end-to-end response time.

### Queueing time

Queueing separates demand and scheduler behaviour from model execution.

### Resource and scheduler metrics

Production systems may monitor active requests, batch composition, KV-cache occupancy, GPU memory, GPU utilisation, request cancellation, and scheduler state.

The companion code returns a small metrics object:

```json
{
  "prompt_tokens": 11,
  "generated_tokens": 40,
  "prefill_ms": 84.231,
  "time_to_first_token_ms": 85.104,
  "mean_inter_token_latency_ms": 31.772,
  "decode_tokens_per_second": 31.107
}
```

Those numbers are illustrative. Results depend on hardware, model, prompt, output length, software versions, operating system, background load, and generation settings.

The benchmark script performs a warm-up before recording repeated runs:

```python
generate(runtime, prompt, config)  # warm-up
results = [
    generate(runtime, prompt, config).metrics
    for _ in range(runs)
]
```

Warm-up reduces the chance that one-time effects such as model loading, memory allocation, kernel initialisation, or file caching dominate the measurement.

---

## 11. Running the example

The code is available here:

**GitHub repository:** [INSERT GITHUB REPOSITORY LINK]

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the repository:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Inspect tokenisation and generation:

```bash
python scripts/inspect_prompt.py \
  --prompt "Explain why the sky is blue in one sentence."
```

Start the server:

```bash
uvicorn llm_request_journey.api:app --reload
```

Call the streaming endpoint from another terminal:

```bash
python scripts/client.py \
  --prompt "Explain what an inference server does."
```

Run the small latency experiment:

```bash
python scripts/benchmark.py \
  --prompt "A concise definition of machine learning is" \
  --runs 5
```

The default model is `distilgpt2`. It is sufficiently small for an educational local example, but it is not an instruction-tuned assistant. The quality of its response is not the point of the exercise. The purpose is to observe the inference path.

---

## 12. What this example deliberately leaves out

The code maps the conceptual journey, but a modern serving platform is much more complex. It does not implement:

- continuous batching;
- paged KV-cache management;
- prefix caching;
- multi-GPU execution;
- tensor or pipeline parallelism;
- quantisation;
- load balancing;
- admission control;
- priority scheduling;
- speculative decoding;
- autoscaling;
- distributed tracing;
- production authentication;
- safety classifiers;
- robust cancellation;
- structured-output constraints.

It loads one model into one Python process. That is useful for learning because the control flow remains visible.

Optimised serving engines add specialised schedulers, cache managers, kernels, and distributed-execution features because independently processing each request wastes expensive accelerator capacity and handles memory inefficiently.

---

## 13. The complete request journey

The full path can now be summarised:

```text
User enters a prompt
        ↓
Client sends an HTTP request
        ↓
Server validates the request
        ↓
Tokenizer converts text to token IDs
        ↓
Tensors move to the model device
        ↓
Prefill processes the complete prompt
        ↓
Model returns final-position logits and a KV cache
        ↓
Decoding policy selects the first token
        ↓
Server decodes and streams the text fragment
        ↓
Model processes the new token with the KV cache
        ↓
Server repeatedly selects and streams more tokens
        ↓
A stopping condition is reached
        ↓
Server emits metrics and closes the response
```

The visible answer is produced by several interacting layers:

- an application layer;
- a transport layer;
- a tokenisation layer;
- a tensor runtime;
- a transformer model;
- a KV cache;
- a decoding algorithm;
- a streaming protocol;
- an observability layer.

Understanding these boundaries is the first step towards understanding inference engineering.

---

## Key takeaways

1. A decoder-only LLM generates a continuation incrementally rather than retrieving a stored answer.
2. Text is converted into model-specific token IDs before it reaches the model.
3. Prefill processes the prompt and constructs reusable attention state.
4. The model produces logits; a decoding strategy converts them into a token choice.
5. Decode extends the sequence one token at a time.
6. The KV cache avoids recomputing the whole preceding sequence during every decode step.
7. Streaming exposes output before the complete response is ready.
8. TTFT, inter-token latency, throughput, token counts, queueing, and memory describe different aspects of performance.
9. The neural network is only one component in an inference system.
10. Production serving requires scheduling, batching, cache management, optimised kernels, and distributed-systems engineering.

---

## Next: Understanding tokenisation

This article treated tokenisation as one stage in a longer pipeline. The next article can examine:

- how subword tokenisation works;
- why token boundaries can be surprising;
- how vocabulary size affects model behaviour;
- how Unicode and whitespace are represented;
- why the same text has different token counts across models;
- how tokenisation affects context limits, latency, and cost.

---

# What Happens When You Send a Prompt to an LLM?

You type a question into a chat box, press Enter, and within a fraction of a second words start to appear. It feels as though the model has looked up an answer and is reading it back to you. It hasn't. There is no finished answer anywhere inside the model. The response is generated one token at a time, and each new token is predicted from your prompt plus every token produced so far.

Quite a lot also happens before that first word shows up. The request is validated, the text is split into tokens, tensors are moved onto the right hardware, and the model reads the whole prompt in one pass. If you've ever wondered why a long prompt makes the first word slower to arrive, or why "tokens per second" and "time to first token" are quoted as separate numbers, the answers are in this pipeline.

In this post I follow one request from the moment it arrives to the moment the last token is streamed back. The [companion repository](https://github.com/alanflood/understanding-llm-inference-part-1) implements every stage in a few hundred lines of Python with FastAPI, PyTorch, Hugging Face Transformers and a small decoder-only model. The goal is not a production inference platform. It is to make the inference path visible.

## What you'll learn

We'll follow the request through eight stages:

1. The application receives and validates the request.
2. The tokeniser converts text into token IDs.
3. The model processes the complete prompt during **prefill**.
4. The output logits give a score to every possible next token.
5. A decoding strategy selects one token.
6. The model reuses its **KV cache** during autoregressive decoding.
7. Text fragments are streamed back to the client.
8. The server records latency and throughput measurements.

Along the way you'll see why prefill and decode behave so differently on hardware, what time to first token (TTFT) and inter-token latency actually measure, and a few traps that catch people when they stream tokens or benchmark a model.

## The request begins outside the model

Suppose a user enters:

> Explain why the sky is blue in one sentence.

A client might send this JSON:

```json
{
  "prompt": "Explain why the sky is blue in one sentence.",
  "max_new_tokens": 48,
  "temperature": 0.8,
  "top_k": 40,
  "seed": 7
}
```

Before the model sees anything, the inference service has application work to do. It may need to check:

- that a prompt is present
- that the request fits within the model's context length
- that the generation parameters are valid
- that the caller is authenticated and authorised
- that the service has capacity
- which model and model version should handle the request
- whether a usage or safety policy applies

The model does none of this. These are jobs for the service around it. The example API uses Pydantic for the shape of the request:

```python
class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject misspelt parameters

    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0, le=2)  # 0 = greedy
    top_k: int = Field(default=40, ge=0, le=500)  # 0 = no top-k filter
    seed: int = Field(default=7, ge=0)
```

`extra="forbid"` is a small thing that saves real debugging time: a client that sends `"temprature": 0.5` gets a 422 error instead of silently running at the default temperature.

Some checks can't be done by Pydantic alone, because they're measured in tokens rather than characters. The model used here, `distilgpt2`, can attend over at most 1,024 positions, and that budget has to hold the prompt *and* everything generated. So the server tokenises the prompt and rejects the request up front if it won't fit:

```python
def check_prompt(runtime, prompt, config):
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    prompt_tokens = len(runtime.tokenizer(prompt)["input_ids"])
    if prompt_tokens + config.max_new_tokens > runtime.max_context:
        raise ValueError("... exceeds the model's context window of 1024 tokens")
    return prompt_tokens
```

Without that check, a long prompt doesn't fail politely. It fails deep inside the model with an `IndexError` when generation runs past the last position embedding, and the client gets an HTTP 500 halfway through a response.

A production platform puts more in front of the model worker: an API gateway, authentication, rate limiting, admission control, routing and scheduling. The language model is one component inside an inference system, not the whole system.

## Text becomes tokens

Neural networks work with numbers, not strings, so the first model-specific step is tokenisation:

```python
encoded = tokenizer(prompt, return_tensors="pt")
input_ids = encoded["input_ids"]
```

Here's what `distilgpt2`'s tokeniser actually does with our prompt. The companion script prints each token ID alongside the text it stands for:

```text
Prompt tokens:
    0: id=18438  text='Expl'
    1: id=391    text='ain'
    2: id=1521   text=' why'
    3: id=262    text=' the'
    4: id=6766   text=' sky'
    5: id=318    text=' is'
    6: id=4171   text=' blue'
    7: id=287    text=' in'
    8: id=530    text=' one'
    9: id=6827   text=' sentence'
   10: id=13     text='.'
```

A few things stand out. "Explain" is split into two pieces, `Expl` and `ain`, because the capitalised word isn't common enough to earn a single entry in the vocabulary. Most words carry their leading space with them (`' sky'`, not `'sky'`). The full stop is a token of its own. Nine words and a full stop become eleven tokens.

In general a token might be:

- a complete common word
- part of a longer word
- punctuation
- whitespace combined with text
- a byte-level fragment of a character
- a special control symbol, such as end-of-sequence

Those byte-level fragments matter more than they look, and we'll come back to them when we stream the output.

Each token ID indexes a learned embedding vector. For a prompt of $n$ tokens and a model with hidden width $d$, the initial representation is a matrix

$$
X \in \mathbb{R}^{n \times d}
$$

with one row per token position. The model also receives positional information, so that it can tell apart sequences that contain the same tokens in a different order. The key point is that the model sees a sequence of vocabulary IDs, not the sentence as you and I read it.

## Tensors and weights must be on the same device

The tokeniser returns tensors, and they have to live on the same device as the model:

```python
input_ids = encoded["input_ids"].to(device)
attention_mask = encoded["attention_mask"].to(device)
```

The device might be a CPU, an Apple GPU through MPS, a CUDA GPU, several GPUs using model parallelism, or another accelerator. The example picks one automatically:

```python
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
```

The model weights must be resident on, or reachable from, that device too. This is why memory is one of the central constraints in inference engineering. Weights are only part of the footprint: the system also needs room for temporary activations, runtime workspaces, the KV cache, and many requests at once.

Data type matters as well. A parameter stored in 32 bits takes twice the memory of one stored in 16 bits, which is why the example loads the model in `float16` on CUDA. Quantised formats go further still, trading some accuracy and kernel support for less memory and bandwidth.

Automatic device selection is a convenience, not a controlled benchmark. CPU, MPS and CUDA timings aren't directly comparable unless you control the hardware, model, software versions, warm-up and measurement method.

## Prefill processes the complete prompt

The first big model operation is usually called **prefill**, or prompt processing. The decoder-only transformer processes every prompt token in a single forward pass. Causal masking stops each position from attending to later positions, but all the prompt positions can still be computed in parallel.

The companion code makes exactly one model call for the whole prompt:

```python
with torch.inference_mode():
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )

logits = output.logits[:, -1, :]
kv_cache = output.cache
```

Two outputs matter here.

### Logits

For every position in the sequence, the model produces one raw score for each token in its vocabulary. These scores are the **logits**. With batch size $B$, sequence length $N$ and vocabulary size $V$ the logits tensor has shape

$$
[B, N, V]
$$

For `distilgpt2`, $V$ is 50,257. To choose the token straight after the prompt, we only need the final position, which is what `output.logits[:, -1, :]` selects.

### The KV cache

Every self-attention layer computes a key and a value vector for each position in the sequence. During generation, the earlier tokens never change, so recomputing their keys and values every time a new token is added would repeat a lot of work. With `use_cache=True` the model hands those tensors back to us in `output.cache`. (Older versions of Transformers called this `past_key_values`. Recent versions name it `cache` and are phasing the old name out.)

The cache speeds up decoding, but it costs memory. Its size grows with sequence length and also depends on the number of layers, the attention-head configuration, the batch size and the cache data type. In short, prefill reads the prompt once and builds attention state that every later step can reuse.

## The model produces scores, not an answer

The final-position logits are not a word, let alone a sentence. A decoding rule has to turn them into one token choice. Softmax converts logits $z$ into probabilities:

$$
P(i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

and then the server applies a generation strategy.

### Greedy decoding

Greedy decoding always takes the largest logit:

```python
next_token = torch.argmax(logits, dim=-1, keepdim=True)
```

It's deterministic, but repeatedly making the locally most likely choice doesn't always give the most natural continuation. Small models in particular tend to fall into loops. In the example, a temperature of 0 selects greedy decoding.

### Temperature

Temperature rescales the logits before softmax:

```python
scaled = logits / temperature
```

A temperature below 1 sharpens the distribution towards the top candidates. A temperature above 1 flattens it, giving lower-ranked tokens more probability. Temperature changes how we sample from the model; it doesn't change what the model knows.

### Top-k sampling

Top-k sampling discards all but the $k$ highest-scoring candidates and samples from what's left:

```python
cutoff = torch.topk(scaled, k=k, dim=-1).values[..., -1, None]
scaled = torch.where(scaled < cutoff, float("-inf"), scaled)
probabilities = torch.softmax(scaled, dim=-1)
next_token = torch.multinomial(probabilities.cpu(), num_samples=1, generator=generator)
```

Two details in that last line are deliberate. The `generator` is a `torch.Generator` seeded from the request's `seed`, so each request has its own random state. If you seed PyTorch's global generator instead, two requests running at the same time in a server's thread pool interfere with each other and the seed stops meaning anything. Sampling on the CPU means the same seed gives the same tokens whether the model runs on a CPU, an Apple GPU or a CUDA GPU. Moving one row of 50,257 probabilities to the CPU costs next to nothing.

Other strategies include top-p (nucleus) sampling, repetition penalties, stop sequences, constrained decoding, beam search and speculative decoding. The general point is that generation combines model computation with a decoding policy: the same logits can produce quite different text under different sampling settings.

## The first output token becomes available

Once a token has been chosen, its ID is turned back into text and sent to the client. At that moment the user sees the first part of the answer. The delay from the request arriving to that first visible output is the **time to first token**, or TTFT. In a real system it can include:

- network transit
- API gateway processing
- authentication and validation
- queueing and request scheduling
- tokenisation
- host-to-device transfer
- prefill
- token selection
- detokenisation
- initial streaming overhead

The local example measures from the moment the request reaches the generator: validation, tokenisation, device transfer, prefill and sampling the first token. That's useful for learning, but it isn't a production end-to-end TTFT, because it leaves out the network and everything in front of the model.

TTFT matters because it dominates how responsive a system feels. A model can have excellent steady-state throughput and still feel slow if the user waits several seconds before anything appears.

## Decode extends the sequence one token at a time

After the first token, generation moves into the **decode** phase. The newly chosen token goes back into the model together with the KV cache:

```python
attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, 1))], dim=-1)
with torch.inference_mode():
    output = model(
        input_ids=next_token,
        attention_mask=attention_mask,
        cache=kv_cache,
        use_cache=True,
    )
kv_cache = output.cache
logits = output.logits[:, -1, :]
```

The prompt isn't passed again. The model receives only the new token and the cached keys and values for everything before it, and it returns logits for the following token plus a cache that now includes the new position. The attention mask grows by one each step so that it always covers the full sequence.

The server repeats this loop:

```text
select token
    ↓
stream its text
    ↓
run the model on that token with the KV cache
    ↓
receive the next logits and the updated cache
    ↓
select another token
```

This is autoregressive generation: every token becomes part of the context for predicting the next one. Generation stops when a condition is met, such as:

- the model emits its end-of-sequence token
- the maximum output length is reached
- a stop sequence is matched
- the client cancels
- a time or resource limit is exceeded
- a policy component interrupts generation

Two small details in the companion code are easy to get wrong here. The end-of-sequence token is a stop signal, not content, so it's never streamed to the client. And when the token limit is reached, the loop stops *before* running another forward pass, because that pass would compute logits for a token nobody will ever sample.

How do we know the cache gives the right answer, not just a fast one? The repository's tests run greedy decoding twice, once with the KV cache and once by recomputing the whole sequence from scratch at every step, and check that the two produce identical tokens.

## Prefill and decode are different systems problems

Prefill and decode use the same model, but their workloads are very different.

**Prefill** processes many prompt tokens together. It exposes lots of parallel computation and is often compute-bound. Longer prompts mean more prefill work and usually a longer TTFT.

**Decode** advances each sequence by one token per step. Every step reads all of the model's weights and the growing KV cache in order to do a small amount of new arithmetic. At small batch sizes the hardware sits mostly idle, waiting on memory rather than computation.

That difference is why a production inference server doesn't just call `model.generate()` separately for each user and hope for the best. It schedules work across requests, batches compatible operations together and manages cache memory carefully. A useful mental model:

```text
Prefill: process the prompt and create reusable state.
Decode: extend the sequence one token at a time using that state.
```

Later topics such as continuous batching, PagedAttention, chunked prefill and speculative decoding are much easier to follow once this boundary is clear.

## Tokens are streamed before the response is complete

The service doesn't need to wait for the whole continuation. It can send each text fragment as soon as it exists. The example uses Server-Sent Events (SSE):

```python
def sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
```

Each token becomes an event, and FastAPI keeps the HTTP response open while they're produced:

```python
return StreamingResponse(
    stream(),
    media_type="text/event-stream",
    headers={"Cache-Control": "no-cache"},
)
```

On the other end, the client prints each fragment the moment it arrives:

```python
if event == "token":
    print(data["text"], end="", flush=True)
```

### Tokens are not characters

Here's a trap that the tokeniser output above hinted at. `distilgpt2` uses a byte-level tokeniser, so a single character can be split across several tokens. The emoji 😀 is four bytes in UTF-8, and the tokeniser spreads it over two tokens. Decode either of those tokens on its own and you get `'�'`, the Unicode replacement character. Stream token by token naively and your users see garbage wherever an emoji or an unusual accented character appears.

The fix is incremental detokenisation. Rather than decoding each token on its own, decode the whole sequence so far, send only the new text, and hold back any incomplete character at the end until the next token completes it:

```python
class IncrementalDecoder:
    def __init__(self, tokenizer):
        self._tokenizer, self._ids, self._emitted = tokenizer, [], ""

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self._tokenizer.decode(self._ids, clean_up_tokenization_spaces=False)
        if text.endswith("�") or not text.startswith(self._emitted):
            return ""  # wait for the rest of the character
        fragment = text[len(self._emitted):]
        self._emitted = text
        return fragment
```

Some token events therefore carry an empty string, and the next one carries the complete character. Production serving engines do the same thing, with more care over performance.

Streaming raises other engineering questions too, which the example deliberately leaves alone:

- proxies may buffer small writes
- clients may disconnect, and cancellation should reach the worker
- moderation may have to work on partial text
- slow clients mustn't be able to tie up server resources indefinitely

## What should an inference system measure?

Total response time on its own doesn't explain how a system behaves. These are the measurements that do.

- **Prompt tokens** drive prefill work and cache allocation.
- **Generated tokens** set the number of decode iterations.
- **Time to first token** is the wait before output begins.
- **Inter-token latency** is the gap between consecutive output tokens, which decides how smoothly text appears. With $n$ generated tokens there are $n - 1$ gaps.
- **Tokens per second** is output throughput. Always say what it's measured over: one request, one model replica, one accelerator, or the whole service. In this project `decode_tokens_per_second` measures steady-state decode for a single request: the tokens after the first, divided by the time spent producing them.
- **Queueing time** separates demand and scheduler behaviour from model execution.
- **Resource and scheduler metrics** cover what production systems also watch: active requests, batch composition, KV-cache occupancy, GPU memory and utilisation, cancellations and scheduler state.

One subtlety when timing GPU code: CUDA and MPS calls return before the work has finished. Unless you synchronise the device before reading the clock, you measure how long it took to *queue* the work, not to do it. The example calls `torch.cuda.synchronize()` (or `torch.mps.synchronize()`) around every timed region.

## Worked example: one request, end to end

Time to run it. Clone the [repository](https://github.com/alanflood/understanding-llm-inference-part-1), then create and activate a virtual environment:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the package with its development extras:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The default model is `distilgpt2`. It's small enough to run comfortably on a laptop CPU, but it's a 2019-era base model, not an instruction-tuned assistant, so don't expect it to actually explain why the sky is blue. The quality of the answer isn't the point. The point is to watch the inference path. The first run downloads about 350 MB of weights from the Hugging Face Hub.

### Inspecting one prompt

```bash
python scripts/inspect_prompt.py \
  --prompt "Explain why the sky is blue in one sentence."
```

This prints the token table from earlier, then generates 40 tokens and reports the metrics. On my machine, a laptop with a 12-thread Intel CPU and no GPU, the output ended like this:

```text
Metrics:
  prompt_tokens: 11
  generated_tokens: 40
  stop_reason: max_new_tokens
  tokenize_ms: 0.129
  prefill_ms: 41.31
  time_to_first_token_ms: 68.777
  mean_inter_token_latency_ms: 24.98
  decode_tokens_per_second: 40.031
```

Tokenisation is effectively free at well under a millisecond. Prefill over all 11 prompt tokens took about 41 ms, and each later token about 25 ms, so the model produces roughly 40 tokens per second. As for the "answer", distilgpt2 wandered off into a made-up dialogue about the earth and the moon, which is exactly what a small base model does with a question.

### Streaming over HTTP

Start the server:

```bash
uvicorn llm_request_journey.api:app --reload
```

The model loads once, at start-up, so the first user doesn't pay for it. From a second terminal you can run the client script, or look at the raw event stream with `curl`. Here's a three-token request:

```bash
curl -N -X POST localhost:8000/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain what an inference server does.", "max_new_tokens": 3}'
```

```text
event: metadata
data: {"model": "distilgpt2", "device": "cpu"}

event: token
data: {"token_id": 198, "text": "\n", "position": 0, "elapsed_ms": 39.294}

event: token
data: {"token_id": 198, "text": "\n", "position": 1, "elapsed_ms": 64.237}

event: token
data: {"token_id": 198, "text": "\n", "position": 2, "elapsed_ms": 88.072}

event: metrics
data: {"prompt_tokens": 8, "generated_tokens": 3, "stop_reason": "max_new_tokens", "tokenize_ms": 0.259, "prefill_ms": 35.915, "time_to_first_token_ms": 39.256, "mean_inter_token_latency_ms": 23.725, "decode_tokens_per_second": 42.149}

event: done
data: {"status": "complete"}
```

You can read the whole journey off this stream. The first token was ready 39 ms after the request reached the generator, and almost all of that was the 36 ms prefill. After that, tokens arrived about every 24 ms, the decode rhythm. (All three happen to be newline characters, token 198. Base models often open a continuation with a line break.)

Now try a prompt that's too long, roughly 790 tokens with `max_new_tokens` set to 256:

```text
HTTP 400
{"detail": "Prompt (791 tokens) plus max_new_tokens (256) exceeds the model's context window of 1024 tokens"}
```

That's a clean rejection before any work is done, rather than a crash halfway through the stream.

### A small benchmark

```bash
python scripts/benchmark.py \
  --prompt "A concise definition of machine learning is" \
  --runs 5
```

The benchmark uses greedy decoding so that every run does identical work, and it runs once to warm up before timing five runs:

```text
Model: distilgpt2
Device: cpu
Mean prefill ms: 33.142
Mean TTFT ms: 33.931
Mean inter-token ms: 23.369
Mean decode tokens/s: 43.224
```

### Interpreting the results

Compare the two TTFT figures. The single cold run from `inspect_prompt.py` took 69 ms to produce its first token. The warmed-up benchmark averaged 34 ms on a similar-length prompt, half as long. The extra time in the cold run is one-off overhead (memory allocation, lazy initialisation inside PyTorch, cold caches), and a measurement that includes it says more about start-up than about steady-state serving. That's why the benchmark warms up first.

In the warm runs, TTFT is almost exactly the prefill time. Tokenisation, device transfer and sampling together add less than a millisecond, so on this setup the prompt pass dominates the wait for the first token. Decode is steady at about 23 ms per token, or 43 tokens per second, for a single request on a CPU. On a GPU both numbers would be much smaller, and the gap between prefill (parallel over the prompt) and decode (one token at a time) is where serving systems find most of their optimisations.

Your numbers will differ. They depend on the hardware, model, prompt, output length, software versions, operating system, background load and generation settings, so treat mine as an example of the *shape* of the results rather than a benchmark.

## What this example deliberately leaves out

The code maps the conceptual journey, but a modern serving platform does far more. The example has no:

- continuous batching
- paged KV-cache management
- prefix caching
- multi-GPU execution, tensor or pipeline parallelism
- quantisation
- load balancing, admission control or priority scheduling
- speculative decoding
- autoscaling
- distributed tracing
- production authentication
- safety classifiers
- robust cancellation
- structured-output constraints

It loads one model into one Python process. That's a feature for learning, because the control flow stays visible. Optimised serving engines add specialised schedulers, cache managers, kernels and distributed execution because processing each request on its own wastes expensive accelerator time and uses memory badly.

## Common pitfalls

- **Decoding streamed tokens one at a time.** Byte-level tokenisers split characters across tokens, so per-token decoding streams `�` for emoji and many non-English characters. Decode incrementally and hold back incomplete characters.
- **Validating characters instead of tokens.** A 4,000-character limit says nothing about whether prompt plus output fits in the context window. Count tokens, and include `max_new_tokens` in the budget.
- **Benchmarking without a warm-up.** The first request in a fresh process can easily take twice as long as later ones. Warm up, then measure several runs.
- **Timing GPU work without synchronising.** CUDA and MPS calls return before the work finishes. Without `torch.cuda.synchronize()` your timings measure the queue, not the computation.
- **Seeding the global random generator in a server.** Concurrent requests share it, so a per-request seed stops being reproducible. Give each request its own `torch.Generator`.
- **Quoting tokens per second without its scope.** Per-request decode speed, per-GPU throughput and service-wide throughput are different numbers. Say which one you mean.

## Summary

An LLM doesn't retrieve answers. A decoder-only model generates a continuation one token at a time, and a surprising amount of engineering surrounds that loop. The service validates the request, including a token-level check against the context window. The tokeniser turns text into IDs that rarely line up neatly with words. Prefill reads the whole prompt in one parallel pass and builds a KV cache, so decode only has to push one new token through the model at each step. Logits are only scores: a decoding policy (greedy, temperature, top-k) turns them into choices. Streaming gets text to the user early, provided you detokenise carefully. TTFT, inter-token latency, throughput, token counts, queueing and memory each describe a different part of performance, and the neural network itself is only one component of the system that serves it.

Next in the series: **Understanding tokenisation**, a closer look at how subword tokenisers work, why token boundaries can be surprising, and how tokenisation affects context limits, latency and cost.

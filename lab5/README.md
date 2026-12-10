# Lab 5 – Model Quantization

Takes the FP32 ONNX intent classifier from [lab 4](../lab4/) and makes smaller versions of it with ONNX Runtime post-training quantization (PTQ) on Deepnote. The notebook measures each version's test accuracy. A profiler on the Raspberry Pi then measures each version's file size, latency and RAM. The theory is in the lecture `ECAI_05-Part-II_Optimization_II`, slides 132–195, and the API is described in the [ONNX Runtime quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

- [5.1 - Model Quantization.ipynb](<5.1 - Model Quantization.ipynb>) is the Deepnote notebook. It quantizes `intent_classifier.onnx` in three ways (weight-only, dynamic and static) and prints the test accuracy of each result.
- [profile_onnx_runtime.py](profile_onnx_runtime.py) runs one model on the Pi several times with ONNX Runtime profiling turned on. It prints the file size, the median latency, the peak memory held by ONNX Runtime, and the time spent in each node.

## Hardware

- Raspberry Pi 4 Model B

## Quantization variants

All variants start from `results/intent_classifier.onnx` and are written to `results/`.

| Variant | Output file | What is quantized | Settings |
|---------|-------------|-------------------|----------|
| FP32 | `intent_classifier.onnx` | Nothing. This is the lab 4 baseline | – |
| 4-bit weight-only | `w_int4.onnx` | Weights of `MatMul` and `Gather` (the embeddings) | `MatMulNBitsQuantizer`, 4 bits, blocks of 128, asymmetric, `accuracy_level=4` |
| Dynamic 8-bit | `d_8bitF.onnx` | `MatMul`/`Gemm` weights ahead of time, activations at run time | `quantize_dynamic`, `QInt8` weights, per-channel, `reduce_range=False` |
| Dynamic 8-bit (reduce range) | `d_8bitT.onnx` | Same | Same, with `reduce_range=True` (weights use 7 bits) |
| Static INT8 (QDQ) | `s_int8QDQ.onnx` | `MatMul`/`Gemm` weights and activations | `quantize_static`, `QInt8` weights and activations, per-channel, MinMax calibration, `QuantFormat.QDQ` |
| Static INT8 (QOperator) | `s_int8QOperator.onnx` | Same | Same, with `QuantFormat.QOperator` |

Dynamic quantization skips the two attention `MatMul`s in each layer, which multiply queries by keys and scores by values. Both of their inputs are activations, so they stay FP32. The quantization log reports this as `Ignore MatMul due to non constant B`.

Static quantization fixes the activation ranges in advance. To get them, it runs the model on a calibration set: the 400 sentences of `train.jsonl`, read by the `DataReader` class in the notebook.

## 1. Quantization (Deepnote)

1. Open the notebook on Deepnote. The lab page links it.
2. Upload these files next to it:
   - `results/intent_classifier.onnx` from lab 4's training run
   - [train.jsonl](../lab4/train.jsonl), used for calibration
   - [test.jsonl](../lab4/test.jsonl), used for evaluation
3. Run all cells. The notebook writes each variant to `results/` and prints its accuracy. `test_accuracy()` sends the 200 test sentences to ONNX Runtime on the CPU one at a time, each padded to 64 tokens, and counts the correct predictions.
4. Download the `.onnx` files. For the Pi you also need `tokenizer.json` and `labels.json` from lab 4's `results/`.

## Setup (on the Raspberry Pi, run once)

```bash
cd lab5

# Create a virtual env that can also see the modules already installed on the Pi
python3 -m venv --system-site-packages env

# Activate it
source env/bin/activate

# Install what the profiler needs
pip install onnxruntime tokenizers numpy

# Check that everything imports
python -c "import onnxruntime, tokenizers, numpy; print('ok')"
```

Then copy the models, the tokenizer and the labels into `lab5/results/`:

```text
lab5/results/
├── intent_classifier.onnx
├── w_int4.onnx
├── d_8bitF.onnx
├── d_8bitT.onnx
├── s_int8QDQ.onnx
├── s_int8QOperator.onnx
├── tokenizer.json
└── labels.json
```

## 2. Profiling on the Pi

The command from the lab page profiles one model:

```bash
cd lab5
source env/bin/activate

python profile_onnx_runtime.py "Start sending measurements to cloud storage." \
  --model-dir results --onnx-path results/intent_classifier.onnx --repeat 30
```

To profile every model in `results/`:

```bash
for m in results/*.onnx; do
  python profile_onnx_runtime.py "Start sending measurements to cloud storage." \
    --model-dir results --onnx-path "$m" --repeat 30
done
```

| Argument | Meaning | Default |
|----------|---------|---------|
| `text` | Sentence to classify | required |
| `--model-dir` | Folder that contains `tokenizer.json` and `labels.json` | `results/quantization/tiny-lora/RPI`, so always pass `results` |
| `--onnx-path` | Model to profile | required |
| `--repeat` | Number of timed inferences | `10` |

The script tokenizes the sentence once and runs the model `--repeat` times on the CPU. It writes the ONNX Runtime trace to `intent_inference_<timestamp>.json` in the current folder and prints:

```text
ONNX Runtime profile
--------------------
Text:       Start sending measurements to cloud storage.
Model:      results/intent_classifier.onnx
Intent:     enable_cloud
Inferences: 30
Trace:      .../lab5/intent_inference_....json

Model and inference summary
  ONNX file size:       ... bytes (... MiB)
  Inference median:     ... ms
  Inference std (pop.): ... ms
  ORT CPU arena held:   ... bytes (... MiB, trace maximum)

Per-node metrics (ORT node events; slowest median first)
...
```

- **Storage** is `ONNX file size`.
- **Median latency** is `Inference median`. Profiling stays on during the timed runs, so the times include its small overhead.
- **RAM** is `ORT CPU arena held`, the largest amount of memory ONNX Runtime's CPU allocator held during the trace.
- The `Intent:` line checks that the model still works. It is not an accuracy measurement, so take accuracy from the notebook.
- The per-node table lists every node by median time, slowest first. It shows which operators the quantized models use in place of the FP32 ones, and how much time each one takes.

## Results

Accuracy comes from the notebook on Deepnote. Storage, latency and RAM come from the profiler on the Pi. A dash (–) means the value has not been measured yet.

| Variant | Accuracy (%) | Δ vs FP32 (pp) | Storage (bytes) | Median latency (ms) | RAM (bytes) |
|---------|--------------|----------------|-----------------|---------------------|-------------|
| FP32 | 98.00 | 0.00 | 57,566,968 | 18.757 | 20,172,624 |
| 4-bit weight-only | 92.00 | −6.00 | 8,902,309 | 16.410 | 4,310,095 |
| Dynamic 8-bit | 26.50 | −71.50 | 43,759,659 | 14.080 | 6,005,757 |
| Dynamic 8-bit (reduce range) | 96.50 | −1.50 | 43,759,659 | 13.718 | 6,005,757 |
| Static INT8 (QDQ) | 68.00 | −30.00 | 43,808,889 | 18.122 | 6,006,161 |
| Static INT8 (QOperator) | 69.00 | −29.00 | 43,770,756 | 17.525 | 6,006,161 |

Dynamic 8-bit loses most of its accuracy without `reduce_range` and almost none with it. The ONNX Runtime docs explain that on x86-64 CPUs with AVX2 or AVX-512, the 8-bit kernels can saturate: an intermediate sum does not fit in 16 bits and gets clamped. For a large accuracy drop they suggest `reduce_range`, which keeps the weights to 7 bits. That is most likely what happens here. The Pi's ARM CPU uses different kernels, so the two dynamic models may not differ as much there. On the Pi, `d_8bitF.onnx` still classifies the profiling sentence correctly, but one sentence is not an accuracy measurement.

What the numbers show, compared with FP32:

- **Accuracy.** Dynamic 8-bit with `reduce_range` loses 1.5 points and 4-bit weight-only loses 6. Static INT8 loses about 30 points in both formats. It is the only variant that also quantizes activations to fixed ranges, and MinMax calibration sets each range from the most extreme value seen. Transformer activations have a few large outliers, so most values probably end up with only a few int8 levels.
- **Storage.** 4-bit weight-only is about 6.5× smaller (8.5 MiB against 54.9 MiB). It is the only variant that also quantizes the `Gather`, which holds the word-embedding table: 30,522 × 312 values, about 38 MB in FP32. The 8-bit variants quantize only `MatMul`/`Gemm` and save about a quarter (41.7 MiB).
- **RAM.** Every quantized model holds much less than FP32's 19.2 MiB: about 5.7 MiB for the 8-bit variants and 4.1 MiB for 4-bit.
- **Latency.** Dynamic 8-bit is the fastest, about 25 % faster than FP32 (13.7 to 14.1 ms against 18.8 ms). 4-bit weight-only is about 12 % faster. Static INT8 (17.5 and 18.1 ms) is within the run-to-run spread of FP32, whose standard deviation is 4.3 ms.

`results/` and the `intent_inference_*` traces are git-ignored, so copy the models to the Pi yourself.

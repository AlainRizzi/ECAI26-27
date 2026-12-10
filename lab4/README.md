# Lab 4 – Intent Classification

Trains a small Transformer on Deepnote to recognise the intent of a spoken command, then runs it on a Raspberry Pi with ONNX Runtime. Moonshine (from lab 3) turns speech into text, the classifier picks one of five intents, and the Pi changes how the DHT11 logger from lab 2 behaves: it turns sending readings to Redis on or off, or makes the time between readings longer or shorter.

```text
Microphone → Moonshine ASR → text → intent classifier (ONNX Runtime) → action on the Pi
```

- [4.1 - Lab3 - Training.ipynb](<4.1 - Lab3 - Training.ipynb>) is the Deepnote notebook that fine-tunes TinyBERT with LoRA and exports it to ONNX. (The name says "Lab3", but it is this lab's notebook.)
- [train.jsonl](train.jsonl) and [test.jsonl](test.jsonl) are the dataset.
- [predict_intent.py](predict_intent.py) has `predict_intent(text)`. It loads the model from `results/`, prints the intent, the confidence and the inference times, and returns the intent.
- [Transcriber.py](Transcriber.py) wraps Moonshine's `MicTranscriber` (English, `ModelArch.TINY_STREAMING`) and queues each finished line.
- [DHT11Sensor.py](DHT11Sensor.py) and [DB.py](DB.py) are the sensor and Redis code from lab 2.
- [\_\_main\_\_.py](__main__.py) runs two threads. The sensor thread reads the DHT11 and stores the reading in Redis when cloud is on. The voice thread classifies each transcribed line and runs the matching action.

## Hardware

- Raspberry Pi 4 Model B
- USB microphone, plugged into the Pi
- DHT11 sensor, wired as in lab 2:

| DHT11 | Raspberry Pi |
|-------|--------------|
| VCC   | 3.3V (pin 1) |
| DATA  | GPIO4 (pin 7) |
| GND   | GND (pin 6)  |

## Dataset

Each line of the JSONL files is one sentence and its label:

```json
{"text": "Start remote logging of sensor readings.", "label": "enable_cloud"}
```

There are five balanced classes: 400 training sentences (80 per class) and 200 test sentences (40 per class). No sentence appears in both files.

| Label | Meaning |
|-------|---------|
| `enable_cloud` | Send sensor readings to the cloud |
| `disable_cloud` | Stop sending, keep readings on the device |
| `increase_interval` | More time between measurements |
| `decrease_interval` | Less time between measurements |
| `unknown` | None of the above |

## 1. Training (Deepnote)

1. Create a new Deepnote project from the **ECAI Template**. The template has the dependencies the notebook needs (PyTorch, Transformers, PEFT).
2. Upload the notebook, `train.jsonl` and `test.jsonl` to the project.
3. Run all cells. The notebook trains the model, prints the loss and accuracy after each epoch, and writes the files the Pi needs into `results/`.
4. Download `results/` and copy it to `lab4/results/` on the Pi:

   ```text
   lab4/results/
   ├── intent_classifier.onnx
   ├── tokenizer.json
   └── labels.json
   ```

   The folder also contains the other tokenizer files and `results.json` (settings and per-epoch metrics). The Pi only uses the three files above.

| Setting | Value |
|---------|-------|
| Base model | `huawei-noah/TinyBERT_General_4L_312D` |
| Fine-tuning | LoRA on `query` and `value` (`r=2`, `alpha=4`, dropout `0.05`), classifier head trained in full |
| Trainable parameters | 11,549 of 14,363,362 (0.1 %) |
| Epochs / batch size | 20 / 16 |
| Learning rate | `1e-3` for LoRA, `1e-2` for the head (AdamW) |
| Max sequence length | 64 tokens |
| Seed | 42 |
| Export | ONNX opset 17. Inputs `input_ids` and `attention_mask`, output `logits` |

The saved run in the notebook ends at 98.5 % test accuracy.

## Setup (on the Raspberry Pi, run once)

```bash
cd lab4

# Create a virtual env that can also see the modules already installed on the Pi
# (adafruit_dht, board, redis, ...)
python3 -m venv --system-site-packages env

# Activate it
source env/bin/activate

# Install what the scripts need
pip install python-dotenv moonshine-voice onnxruntime tokenizers numpy

# Check that everything imports
python -c "import adafruit_dht, board, redis, dotenv, moonshine_voice, onnxruntime, tokenizers, numpy; print('ok')"
```

Then create your `.env` from the template and fill in your Redis credentials:

```bash
cp .env.example .env
nano .env
```

## 2. Test the classifier

`predict_intent.py` is a module, not a command-line script. It exposes `predict_intent(text)` so that `__main__.py` can import it. To try it on a few sentences:

```bash
cd lab4
source env/bin/activate

for s in "Start sending measurements to cloud storage." \
         "Can you keep the new readings on the device only?" \
         "Can you let the monitor wait one second more before measuring again?" \
         "Decrease the wait between samples by one second, please." \
         "Can you play some music?"; do
  python -c "import sys; from predict_intent import predict_intent; predict_intent(sys.argv[1])" "$s"
done
```

The first four sentences should give the four device intents, in order. The last one should give `unknown`. Each call prints:

```text
Intent prediction
-----------------
Text:       Start sending measurements to cloud storage.
Intent:     enable_cloud
Confidence: ...%

Inference time
  Tokenization:     ... ms
  Model inference:  ... ms
  Full inference:   ... ms
```

The model folder is the relative path `results`, so run it from `lab4/`. The tokenizer and the ONNX model are loaded on every call. That loading time is not included in the printed times.

## 3. Voice commands

```bash
cd lab4
source env/bin/activate
python __main__.py
```

You should see `DHT11 sensor connected!` and `Redis Connected: True`, then one line per reading (`<mac> {'temperature': ..., 'humidity': ...}`). The first run downloads the Moonshine weights. Speak a command in English. When Moonshine finishes the line, the prediction block from section 2 is printed, followed by the action:

| Intent | What happens | Printed |
|--------|--------------|---------|
| `enable_cloud` | Readings are stored in Redis again | `Connected!` |
| `disable_cloud` | Readings are only printed, not stored | `Disconnected!` |
| `increase_interval` | One more second between readings, up to 10 s | `Adding 1 more second!` |
| `decrease_interval` | One second less between readings, down to 1 s | `Removing 1 second!` |
| `unknown` | Nothing | `Unknown command: unknown` |

It starts with cloud on and 2 s between readings. A new interval takes effect after the current wait ends. At the 1 s and 10 s limits the message is still printed, but the interval does not change.

Try several wordings of each command and a few unrelated sentences. If the intent is wrong, check the `Text:` line first. A bad transcript can give a wrong intent even when the classifier works.

Stop with `Ctrl+C`. If the program does not exit, press `Ctrl+C` again. Leave the env with `deactivate`.

`results/`, `results.zip`, `.env` and `env/` are git-ignored, so copy the trained model to the Pi yourself.

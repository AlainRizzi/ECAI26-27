import adafruit_dht
import argparse
import uuid
import redis
import time
import os
from datetime import datetime
from board import D4
from moonshine_voice import MicTranscriber, ModelArch
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from dotenv import load_dotenv

load_dotenv()

cloud = True
read_freq = 1

class Transcriber:
    def __init__(self, callback):
        self.callback = callback
        self.mic = (
            MicTranscriber()
            .language('en')
            .model_arch(ModelArch.TINY_STREAMING)
            .on_line(self.recv_transcribed_line)
        )
    
    def recv_transcribed_line(self, line):
        self.callback(line.text)
    
    def Start(self):
        self.mic.load()
        self.mic.start()
        
    def Stop(self):
        self.mic.stop()

class DHT11Sensor:
    def __init__(self):
        self.dht_device = None
        self.id = None
    
    def start(self):
        mac = uuid.getnode()
        self.id = ':'.join(f'{(mac >> i) & 0xff:02x}' for i in range(40, -1, -8))

    def connect(self):
        if self.dht_device is not None:
            self.dht_device.exit()
        self.dht_device = adafruit_dht.DHT11(D4)
        print("DHT11 sensor connected!")

    def read(self):
        try:
            timestamp = time.time()
            formatted_datetime = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
            temperature = self.dht_device.temperature
            humidity = self.dht_device.humidity
            return (self.id, {"temperature": temperature, "humidity": humidity}, formatted_datetime)
        except:
            self.connect()
            return (self.id, None, None)

    def stop(self):
        if self.dht_device is not None:
            self.dht_device.exit()
            self.dht_device = None

class DB:
    def __init__(self):
        self._redisHost = os.getenv("REDIS_HOST")
        self._redisPort = os.getenv("REDIS_PORT")
        self._redisUsername = os.getenv("REDIS_USERNAME")
        self._redisPassword = os.getenv("REDIS_PASSWORD")
        if(self._redisHost is None or self._redisPort is None or self._redisUsername is None or self._redisPassword is None):
            raise Exception("env vars not configured")

    def connect(self):
        self.redis_client = redis.Redis(
            host=self._redisHost,
            port=self._redisPort,
            username=self._redisUsername,
            password=self._redisPassword,
        )
        is_connected = self.redis_client.ping()
        print("Redis Connected:", is_connected)
        if not is_connected:
            raise Exception("Could not connect to DB")

    def store(self, id, readings):
        timestamp_ms = int(time.time() * 1000)

        for key in readings.keys():
            self.redis_client.ts().add(
                f"{id}:{key}", timestamp_ms, readings[key]
            )

    def disconnect(self):
        self.redis_client.close()


def softmax(logits):
    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum()
    return probabilities

class PredictIntent:
    def __init__(self, threshold: float = 0.5, model_dir: Path = Path("results")):
        self.threshold = threshold
        self.model_dir = model_dir
        self.labels = json.loads((self.model_dir / "labels.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.intent_session = ort.InferenceSession(
            str(self.model_dir / "intent_classifier_opt.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.gatekeeping_session = ort.InferenceSession(
            str(self.model_dir / "gatekeeper_opt.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def gatekeeping(self, input_ids, attention_mask) -> bool:
        logits = self.gatekeeping_session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0][0]
        return softmax(logits)[1] >= self.threshold

    def predict_intent(self, input_ids, attention_mask) -> str:
        logits = self.intent_session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0][0]
        probabilities = softmax(logits)
        predicted_class_id = int(np.argmax(probabilities))
        return self.labels[predicted_class_id]

    def extract_features(self, text: str):
        encoded = self.tokenizer.encode(text)
        input_ids = np.asarray([encoded.ids], dtype=np.int64)
        attention_mask = np.asarray([encoded.attention_mask], dtype=np.int64)
        return input_ids, attention_mask
    
    def get_intent(self, text: str) -> str:
        input_ids, attention_mask = self.extract_features(text)
        if not self.gatekeeping(input_ids, attention_mask):
            return "unknown"
        return self.predict_intent(input_ids, attention_mask)    

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default = 0.5, help="Threshold for gatekeeping")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("results/quantization/tiny-lora/RPI"),
        help="Directory containing tokenizer.json and labels.json",
    )
    parser.add_argument("--interval", type=int, default = 2, help="Interval to add to readings in seconds")
    
    args = parser.parse_args()

    if args.threshold < 0 or args.threshold > 1:
        parser.error("--threshold must be between 0 and 1")

    if args.interval < 1 or args.interval > 5:
        parser.error("--interval must be between 1 and 5 seconds")

    if not args.model_dir.is_dir():
        parser.error(f"--model-dir must be a directory: {args.model_dir}")

    return args

def main():
    args = parse_args()

    global read_freq, cloud

    predicter = PredictIntent(threshold=args.threshold, model_dir=args.model_dir)

    db = DB()
    db.connect()

    def process_line(line: str):
        global read_freq, cloud
        intent = predicter.get_intent(line)
        print(f"Intent: {intent}")
        if intent == "enable_cloud":
            cloud = True
        elif intent == "disable_cloud":
            cloud = False
        elif intent == "increase_interval":
            read_freq = min(read_freq + args.interval, 5)
        elif intent == "decrease_interval":
            read_freq = max(read_freq - args.interval, 1)

    transcriber = Transcriber(callback=process_line)
    transcriber.Start()

    dht = DHT11Sensor()
    dht.start()
    dht.connect()

    while True:
        id, data, formatted_datetime = dht.read()
        if data is not None:
            print(f"{formatted_datetime} - {id}: temperature = {data["temperature"]}")
            print(f"{formatted_datetime} - {id}: humidity = {data["humidity"]}") 
            if cloud:
                db.store(id, data)
            else:
                print("Cloud telemetry is off")
        time.sleep(read_freq)

if __name__ == "__main__":
    main()
import time
from predict_intent import predict_intent
from Transcriber import Transcriber
from DHT11Sensor import DHT11Sensor
from DB import DB
import threading

from dotenv import load_dotenv

load_dotenv()
read_freq = 2  # seconds
cloud = True

def perform_cmd(cmd):
    global read_freq, cloud
    if cmd == "enable_cloud":
        print("Connected!")
        cloud = True
    elif cmd == "disable_cloud":
        print("Disconnected!")
        cloud = False
    elif cmd == "increase_interval":
        print("Adding 1 more second!")
        if read_freq < 10:
            read_freq += 1
    elif cmd == "decrease_interval":
        print("Removing 1 second!")
        if read_freq > 1:
            read_freq -= 1
    else:
        print(f"Unknown command: {cmd}")

def main():
    t1 = threading.Thread(target=transcriber_thread)
    t2 = threading.Thread(target=sensor_thread)            
    
    t2.start()
    t1.start()
    
    t1.join()
    t2.join()

def transcriber_thread():
    transcriber = Transcriber()
    transcriber.Start()
    try:
        while True:
            time.sleep(0.1)
            line = transcriber.get_line()
            if line is not None:
                intent = predict_intent(line)
                perform_cmd(intent)
    except KeyboardInterrupt:
        transcriber.Stop()
        return
            
def sensor_thread():
    sensor = DHT11Sensor()
    global read_freq, cloud
    sensor.start()
    sensor.connect()
    db = DB()
    db.connect()
    
    try:
        while True:
            id, reading = sensor.read()
            if reading is not None:
                print(id, reading)
                if cloud:
                    db.store(id, reading)
            time.sleep(read_freq)
    except KeyboardInterrupt:
        sensor.stop()
        db.disconnect()
        return
            
if __name__ == "__main__":
    main()

from moonshine_voice import MicTranscriber, ModelArch

class Transcriber:
    def __init__(self):
        self.line_queue = []
        self.mic = (
            MicTranscriber()
            .language('en')
            .model_arch(ModelArch.TINY_STREAMING)
            .on_line(self.recv_transcribed_line)
        )
    
    def recv_transcribed_line(self, line):
        self.line_queue.append(line.text)
    
    def Start(self):
        self.mic.load()
        self.mic.start()
        
    def get_line(self):
        if len(self.line_queue) > 0:
            return self.line_queue.pop(0)
        else:
            return None
        
    def Stop(self):
        self.mic.stop()
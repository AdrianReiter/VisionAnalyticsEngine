import threading
import time
from queue import Queue, Empty
from ultralytics import YOLO

class InferenceWorker(threading.Thread):
    def __init__(self, model_path, input_queue: Queue, output_queue: Queue):
        super().__init__()
        self.model_path = model_path
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.stopped = False
        self.model = None

    def load_model(self):
        print(f"Loading model from {self.model_path}...")
        # Using Ultralytics YOLOv8
        self.model = YOLO(self.model_path)
        print("Model loaded.")

    def run(self):
        self.load_model()
        
        while not self.stopped:
            try:
                # Timeout allows checking self.stopped periodically
                item = self.input_queue.get(timeout=1.0)
                frame = item['frame']
                timestamp = item['timestamp']

                # Run inference with tracking
                # persist=True is needed to maintain track between frames
                results = self.model.track(frame, persist=True, verbose=False)

                # Push results to output queue
                # results is a list of Results objects
                self.output_queue.put({
                    'results': results[0], 
                    'timestamp': timestamp, 
                    'original_shape': frame.shape,
                    'frame': frame  # Pass frame for visualization
                })
                
            except Empty:
                continue
            except Exception as e:
                print(f"Inference error: {e}")
        
        print("InferenceWorker stopped.")

    def stop(self):
        self.stopped = True

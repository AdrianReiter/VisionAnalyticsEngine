import threading
import cv2
import time
from queue import Queue

class VideoSource(threading.Thread):
    def __init__(self, source, frame_queue: Queue, max_queue_size=30):
        super().__init__()
        self.source = source
        self.frame_queue = frame_queue
        self.max_queue_size = max_queue_size
        self.stopped = False

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"Error: Could not open video source {self.source}")
            self.stop()
            return

        while not self.stopped:
            if self.frame_queue.qsize() < self.max_queue_size:
                ret, frame = cap.read()
                if not ret:
                    print("End of video stream.")
                    self.stop()
                    break
                
                # Timestamp could be added here
                timestamp = time.time()
                self.frame_queue.put({'frame': frame, 'timestamp': timestamp})
            else:
                # Drop frame or wait? For real-time, usually drop or brief sleep
                time.sleep(0.01)
        
        cap.release()
        print("VideoSource stopped.")

    def stop(self):
        self.stopped = True

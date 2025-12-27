import sys
import os
import argparse

# Add the project root to sys.path to allow imports from 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import cv2
from queue import Queue, Empty
from src.video_source import VideoSource
from src.inference import InferenceWorker
from src.analytics import AnalyticsEngine

def main():
    parser = argparse.ArgumentParser(description="Vision Analytics Engine Pipeline")
    parser.add_argument("--source", type=str, default="0", help="Path to video file or camera index (default: 0)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLO model (default: yolov8n.pt)")
    args = parser.parse_args()

    # Handle source type (numeric for camera index, string for file)
    source = args.source
    if source.isdigit():
        source = int(source)

    # Queues
    frame_queue = Queue(maxsize=30)
    detection_queue = Queue(maxsize=30)
    display_queue = Queue(maxsize=30)

    # Initialize Workers
    source_thread = VideoSource(source=source, frame_queue=frame_queue)
    inference_thread = InferenceWorker(model_path=args.model, input_queue=frame_queue, output_queue=detection_queue)
    analytics_thread = AnalyticsEngine(input_queue=detection_queue, output_queue=display_queue, log_file_path="events.jsonl")

    print(f"Starting pipeline with source: {source}...")
    
    # Start threads
    source_thread.start()
    inference_thread.start()
    analytics_thread.start()

    try:
        # Main thread loop for display
        while source_thread.is_alive():
            try:
                frame = display_queue.get(timeout=0.1)
                cv2.imshow("Vision Analytics", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nUser requested stop.")
                    break
            except Empty:
                continue
            
    except KeyboardInterrupt:
        print("\nStopping pipeline...")
    finally:
        source_thread.stop()
        inference_thread.stop()
        analytics_thread.stop()
        
        source_thread.join()
        inference_thread.join()
        analytics_thread.join()
        
        cv2.destroyAllWindows()
        print("Pipeline shutdown complete.")

if __name__ == "__main__":
    main()


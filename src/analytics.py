import threading
from queue import Queue, Empty
import json
import time
import cv2
import numpy as np

class AnalyticsEngine(threading.Thread):
    def __init__(self, input_queue: Queue, output_queue: Queue = None, log_file_path: str = "events.jsonl"):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.log_file_path = log_file_path
        self.stopped = False
        
    def log_event(self, event):
        json_event = json.dumps(event)
        print(f"[Analytics] {json_event}")
        try:
            with open(self.log_file_path, "a") as f:
                f.write(json_event + "\n")
        except Exception as e:
            print(f"Error writing to log file: {e}")

    def get_dominant_color(self, frame, box):
        """
        Simple heuristic to get the dominant color of the person's torso.
        Box format: [center_x, center_y, w, h]
        """
        x, y, w, h = box
        
        # Focus on the center area (torso), avoiding head and legs
        x1 = int(max(0, x - w * 0.15))
        x2 = int(min(frame.shape[1], x + w * 0.15))
        y1 = int(max(0, y - h * 0.15))
        y2 = int(min(frame.shape[0], y + h * 0.15))
        
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return (255, 0, 0) # Default Blue

        # Calculate mean color of the ROI
        mean_color = cv2.mean(roi)[:3]
        return mean_color # (B, G, R)

    def run(self):
        # Clear log file on start
        open(self.log_file_path, 'w').close()
        
        while not self.stopped:
            try:
                item = self.input_queue.get(timeout=1.0)
                results = item['results']
                frame_timestamp = item['timestamp']
                original_shape = item['original_shape'] # (H, W, C)
                frame = item.get('frame')
                
                # Check for detections
                if results.boxes is not None:
                    # Get boxes, ids, and classes
                    boxes = results.boxes.xywh.cpu().numpy() # center_x, center_y, w, h
                    
                    if results.boxes.id is not None:
                        ids = results.boxes.id.cpu().numpy()
                    else:
                        ids = [-1] * len(boxes)
                        
                    classes = results.boxes.cls.cpu().numpy()
                    
                    for box, track_id, cls in zip(boxes, ids, classes):
                        cls = int(cls)
                        track_id = int(track_id)
                        
                        # --- PLAYER DETECTION (Class 0) ---
                        if cls == 0:
                            cx, cy = box[0], box[1]
                            
                            # Visualization for Player
                            if frame is not None:
                                x1 = int(cx - box[2]/2)
                                y1 = int(cy - box[3]/2)
                                x2 = int(cx + box[2]/2)
                                y2 = int(cy + box[3]/2)
                                
                                # Get Dynamic Team Color
                                team_color = self.get_dominant_color(frame, box)
                                
                                # Draw Box
                                cv2.rectangle(frame, (x1, y1), (x2, y2), team_color, 2)
                                
                                # Label
                                label = f"#{track_id}" if track_id != -1 else "Player"
                                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, team_color, 2)

                        # --- BALL DETECTION (Class 32) ---
                        elif cls == 32:
                            cx, cy = int(box[0]), int(box[1])
                            
                            # Visualization for Ball
                            if frame is not None:
                                # Draw distinct circle
                                cv2.circle(frame, (cx, cy), 5, (0, 165, 255), -1) # Orange
                                cv2.circle(frame, (cx, cy), 15, (0, 165, 255), 2)
                                cv2.putText(frame, "Ball", (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

                # Pass annotated frame to display queue
                if self.output_queue is not None and frame is not None:
                    self.output_queue.put(frame)

            except Empty:
                continue
            except Exception as e:
                print(f"Analytics error: {e}")
                import traceback
                traceback.print_exc()

        print("AnalyticsEngine stopped.")

    def stop(self):
        self.stopped = True

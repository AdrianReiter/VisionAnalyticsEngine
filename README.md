# Vision Analytics Engine

A modular, high-performance computer vision pipeline designed for industrial monitoring and sports analytics. This engine utilizes a Producer-Consumer architecture to provide real-time spatial and temporal insights from video streams.

## What is being analyzed?

The engine currently performs three layers of analysis on the video stream:

1.  **Object Detection & Tracking**: Using YOLOv8, the system identifies and tracks specific objects (defaulted to **people**) across frames, assigning unique persistent IDs to each individual.
2.  **Zone Intrusion (Spatial)**: The system monitors a user-defined **polygon zone**. It analyzes the centroid of each tracked object to determine if it has entered a restricted or monitored area.
3.  **Dwell Time (Temporal)**: For every object detected within the zone, the engine calculates the **exact duration (in seconds)** the object has remained inside. This is critical for monitoring bottlenecks, safety compliance, or player positioning.

## Key Features

*   **Multithreaded Pipeline**: Decouples video acquisition, AI inference, and data logic to maximize throughput.
*   **Real-time Visualization**: Annotated video feed showing detection boxes, track IDs, and monitoring zones.
*   **Edge Optimized**: Designed to run in containerized environments (Docker) on edge hardware like NVIDIA Jetson or Raspberry Pi.
*   **Persistent Telemetry**: Automatically logs events to `events.jsonl` for offline analysis.
*   **JSON Telemetry**: Outputs structured data ready for MQTT transmission or cloud ingestion.
    ```json
    {"timestamp": 1703673600.42, "event": "intrusion", "id": 7, "dwell_time": 12.5}
    ```

### Usage & Controls

#### Running the Engine
By default, the engine starts with the primary webcam (`source 0`):
```bash
python src/main.py
```

To use a **video file**:
```bash
python src/main.py --source path/to/video.mp4
```

*Note: You can download sample football footage from this [Kaggle Dataset](https://www.kaggle.com/datasets/shreyamainkar/football-soccer-videos-dataset?resource=download&select=1.mp4).*

To use a different **camera index**:
```bash
python src/main.py --source 1
```

To specify a different **YOLO model**:
```bash
python src/main.py --model yolov8s.pt
```

#### Visualization

- **Green Zone**: The monitored area.
- **Blue Box**: Person detected outside the zone.
- **Red Box**: Person detected inside the zone (Intrusion).
- **ID Label**: Shows the unique track ID and current dwell time (if in zone).
- **Controls**: Press `q` while the video window is focused to exit.

## Outputs

- **Console**: Live feed of JSON events.
- **Log File (`events.jsonl`)**: Appends all intrusion and dwell events in JSON Lines format.

## Architecture

-   **VideoSource**: Thread-safe frame capture from RTSP, USB cams, or files.
-   **InferenceWorker**: GPU/CPU accelerated YOLOv8 with ByteTrack persistence.
-   **AnalyticsEngine**: Geospatial logic using Shapely for polygon intersection and state management for dwell tracking.

## Getting Started

### Prerequisites
- Python 3.9+
- Docker & Docker Compose (optional for containerized deployment)

### Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python src/main.py
   ```

### Docker Deployment
Build and start the engine along with a local MQTT broker:
```bash
docker-compose up --build
```

## Configuration
The monitoring zone can be adjusted in `src/analytics.py` by modifying the `zone_normalized` coordinates (0.0 to 1.0 scale).

# IoT Device Fingerprinting System

A machine learning-based system to identify IoT devices based on their network traffic patterns.

## Features

- Random Forest model trained on IoT-23 dataset
- Identifies 5 device types: SmartSpeaker, SmartThermostat, SmartBulb, SmartLock, SmartCamera
- Web UI for manual feature input and sample testing
- Dockerized for easy deployment
- REST API for predictions

## Quick Start with Docker

```bash
docker-compose up -d
```

Access the web UI at: http://localhost:5001

## Local Development

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Train the model:
```bash
python train_model.py
```

3. Run the app:
```bash
python app.py
```

## Usage

### Web UI
- Open http://localhost:5001
- Enter network traffic features manually, or
- Click "Test with Sample" to test with random samples from the dataset

### API Endpoints

**Predict with features:**
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"packet_count": 100, "tcp_ratio": 0.5, ...}}'
```

**Test with sample:**
```bash
curl -X POST http://localhost:5001/predict_sample \
  -H "Content-Type: application/json" \
  -d '{"row": 10}'
```

## Model Performance

- Accuracy: 100% (on test set)
- Dataset: 5000 samples (1000 per device type)
- Features: 48 network traffic features

## Files

- `train_model.py` - Model training script
- `app.py` - Flask web application
- `templates/index.html` - Web UI
- `model/` - Trained model and encoders
- `iot23_sample.csv` - Dataset
- `Dockerfile` - Docker image definition
- `docker-compose.yml` - Docker compose configuration

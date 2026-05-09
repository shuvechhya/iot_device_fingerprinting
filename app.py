from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

label_encoder = joblib.load('model/label_encoder.pkl')
feature_names = joblib.load('model/feature_names.pkl')
feature_means = joblib.load('model/feature_means.pkl')

available_models = {}
model_scalers = {}

for name in ['random_forest', 'svm']:
    model_path = f'model/{name}_model.pkl'
    if os.path.exists(model_path):
        available_models[name] = joblib.load(model_path)
        scaler_path = f'model/{name}_scaler.pkl'
        if os.path.exists(scaler_path):
            model_scalers[name] = joblib.load(scaler_path)

default_model = 'random_forest' if 'random_forest' in available_models else list(available_models.keys())[0]

def get_feature_values(features):
    feature_mapping = {
        'flow_duration': 'avg_inter_arrival',
        'protocol': 'tcp_ratio',
    }
    
    mapped_features = {}
    for k, v in features.items():
        mapped_key = feature_mapping.get(k, k)
        mapped_features[mapped_key] = v
    
    return [float(mapped_features.get(f, feature_means.get(f, 0))) for f in feature_names]

@app.route('/')
def index():
    return render_template('index.html', features=feature_names, models=list(available_models.keys()), default_model=default_model)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = data.get('features', {})
        model_name = data.get('model', default_model)
        
        if model_name not in available_models:
            return jsonify({'success': False, 'error': f'Model {model_name} not found'})
        
        model = available_models[model_name]
        
        feature_values = get_feature_values(features)
        X = np.array(feature_values).reshape(1, -1)
        
        if model_name in model_scalers:
            X = model_scalers[model_name].transform(X)
        
        prediction = model.predict(X)
        probabilities = model.predict_proba(X)
        
        device_type = label_encoder.inverse_transform(prediction)[0]
        confidence = float(np.max(probabilities))
        
        all_probs = {
            label_encoder.inverse_transform([i])[0]: float(probabilities[0][i])
            for i in range(len(probabilities[0]))
        }
        
        return jsonify({
            'success': True,
            'device_type': device_type,
            'confidence': confidence,
            'probabilities': all_probs,
            'model_used': model_name,
            'missing_features': [f for f in feature_names if f not in features]
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/predict_sample', methods=['POST'])
def predict_sample():
    try:
        import csv
        sample_data = request.get_json()
        row_idx = int(sample_data.get('row', 0))
        model_name = sample_data.get('model', default_model)
        
        if model_name not in available_models:
            model_name = default_model
        
        model = available_models[model_name]
        
        with open('iot23_sample.csv', 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            for i, row in enumerate(reader):
                if i == row_idx:
                    features = {header[j]: row[j] for j in range(len(header)) if header[j] != 'ja3_hash'}
                    device_label = features.pop('device_label', 'Unknown')
                    
                    feature_values = get_feature_values(features)
                    X = np.array(feature_values).reshape(1, -1)
                    
                    if model_name in model_scalers:
                        X = model_scalers[model_name].transform(X)
                    
                    prediction = model.predict(X)
                    probabilities = model.predict_proba(X)
                    
                    predicted_device = label_encoder.inverse_transform(prediction)[0]
                    confidence = float(np.max(probabilities))
                    
                    return jsonify({
                        'success': True,
                        'actual_device': device_label,
                        'predicted_device': predicted_device,
                        'confidence': confidence,
                        'correct': device_label == predicted_device,
                        'model_used': model_name
                    })
                    
        return jsonify({'success': False, 'error': 'Row not found'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/compare', methods=['POST'])
def compare_models():
    try:
        data = request.get_json()
        features = data.get('features', {})
        
        feature_values = get_feature_values(features)
        X = np.array(feature_values).reshape(1, -1)
        
        results = {}
        for name, model in available_models.items():
            X_scaled = X.copy()
            if name in model_scalers:
                X_scaled = model_scalers[name].transform(X_scaled)
            
            prediction = model.predict(X_scaled)
            probabilities = model.predict_proba(X_scaled)
            device_type = label_encoder.inverse_transform(prediction)[0]
            confidence = float(np.max(probabilities))
            
            results[name] = {
                'device_type': device_type,
                'confidence': confidence
            }
        
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

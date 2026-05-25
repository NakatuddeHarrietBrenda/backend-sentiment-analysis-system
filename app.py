from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os
from pathlib import Path

app = Flask(__name__)
CORS(app)

# Load model and vectorizer
model_path = Path(__file__).parent / 'model.pkl'
vectorizer_path = Path(__file__).parent / 'vectorizer.pkl'

try:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    vectorizer = None

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'Student Feedback Sentiment Analysis API', 'status': 'running'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Vectorize the input text
        text_vec = vectorizer.transform([text])
        
        # Make prediction
        prediction = model.predict(text_vec)[0]
        confidence = float(max(model.predict_proba(text_vec)[0]))
        
        # Map prediction to sentiment
        sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        sentiment = sentiment_map.get(prediction, 'unknown')
        
        return jsonify({
            'text': text,
            'sentiment': sentiment,
            'prediction': int(prediction),
            'confidence': round(confidence * 100, 2)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    try:
        data = request.json
        texts = data.get('texts', [])
        
        if not texts:
            return jsonify({'error': 'No texts provided'}), 400
        
        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Vectorize texts
        texts_vec = vectorizer.transform(texts)
        
        # Make predictions
        predictions = model.predict(texts_vec)
        confidences = [float(max(conf)) for conf in model.predict_proba(texts_vec)]
        
        # Map predictions to sentiments
        sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        results = []
        for text, pred, conf in zip(texts, predictions, confidences):
            results.append({
                'text': text,
                'sentiment': sentiment_map.get(pred, 'unknown'),
                'prediction': int(pred),
                'confidence': round(conf * 100, 2)
            })
        
        # Calculate statistics
        sentiments = [r['sentiment'] for r in results]
        stats = {
            'positive': sentiments.count('positive'),
            'negative': sentiments.count('negative'),
            'neutral': sentiments.count('neutral'),
            'total': len(sentiments)
        }
        
        return jsonify({
            'results': results,
            'statistics': stats
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)

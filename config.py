# Config and constants for the sentiment analysis system

# Model Configuration
MODEL_CONFIG = {
    'max_features': 5000,
    'ngram_range': (1, 2),
    'min_df': 2,
    'max_df': 0.8,
    'stop_words': 'english'
}

# Training Configuration
TRAINING_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'stratify': True,
    'max_iter': 1000
}

# Sentiment Labels
SENTIMENT_LABELS = {
    0: 'negative',
    1: 'neutral',
    2: 'positive'
}

# Reverse mapping
SENTIMENT_TO_LABEL = {v: k for k, v in SENTIMENT_LABELS.items()}

# Emoji mapping for UI
SENTIMENT_EMOJI = {
    'positive': '😊',
    'negative': '😞',
    'neutral': '😐'
}

# Color mapping for UI
SENTIMENT_COLORS = {
    'positive': '#4CAF50',
    'negative': '#f44336',
    'neutral': '#FF9800'
}

# Model file paths
MODEL_PATH = 'model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'
DATASET_PATH = '../Dataset/feedback.csv'

# API Configuration
API_HOST = '127.0.0.1'
API_PORT = 5000
DEBUG_MODE = True

# Data preprocessing settings
MIN_TEXT_LENGTH = 5
MAX_TEXT_LENGTH = 1000

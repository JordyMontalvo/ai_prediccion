# MLM Leadership Prediction - Configuration
# Configuración del sistema de predicción

# Configuración de MongoDB
MONGODB_CONFIG = {
    'host': 'localhost',
    'port': 27017,
    'database': 'sifrah',
    'username': None,  # Configurar si es necesario
    'password': None,  # Configurar si es necesario
    'auth_source': 'admin'
}

# Configuración del modelo
MODEL_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
    'scoring': 'f1_weighted'
}

# Configuración de features
FEATURE_CONFIG = {
    'min_network_size': 1,
    'min_transactions': 0,
    'min_affiliations': 0,
    'leadership_thresholds': {
        'low': 40,
        'medium': 70,
        'high': 100
    }
}

# Configuración de archivos
FILE_CONFIG = {
    'features_file': 'data/mlm_features.csv',
    'model_file': 'models/mlm_leadership_model_real_data.pkl',
    'results_dir': 'results/'
}

#!/usr/bin/env python3
"""
Train MLM Leadership Model with Network Quality Variables
Entrenar modelo con variables de calidad de red según criterios del dueño.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

class NetworkQualityMLMTrainer:
    def __init__(self):
        self.features_df = None
        self.model = None
        self.scaler = None
        
        # Variables de CALIDAD DE RED (las más importantes)
        self.quality_variables = [
            # Variables clave de directos productivos
            'direct_affiliates_count',        # Directos afiliados
            'direct_monthly_activations',     # Directos que se activan mensualmente
            'direct_productivity_ratio',      # % de directos productivos
            'direct_affiliate_ratio',         # % de directos afiliados
            'direct_activation_ratio',        # % de directos que se activan
            
            # Variables de activación personal
            'personal_monthly_activations',   # Activaciones personales mensuales
            'personal_activation_consistency', # Consistencia de activación
            'months_activated',               # Meses con activación
            
            # Variables de calidad de red
            'productive_network_size',        # Tamaño de red productiva
            'network_quality_score',          # Score de calidad de red
            
            # Variables tradicionales mantenidas
            'days_since_affiliation',
            'network_level',
            'children_count',
            'network_size',
            'total_affiliations',
            'affiliation_frequency',
            'total_activations',
            'total_collects',
            
            # Scores calculados
            'engagement_score',
            'growth_potential',
            'leadership_score'
        ]
        
    def load_network_quality_data(self):
        """Load network quality features"""
        print("📊 Cargando datos de calidad de red...")
        
        try:
            self.features_df = pd.read_csv('../../data/mlm_features_network_quality.csv')
            print(f"✅ Datos cargados: {len(self.features_df)} usuarios")
            print(f"📊 Variables disponibles: {len(self.features_df.columns)}")
            
            return True
        except Exception as e:
            print(f"❌ Error cargando datos: {e}")
            return False
    
    def create_leadership_labels(self):
        """Create leadership labels based on network quality"""
        print("🏷️ Creando etiquetas basadas en CALIDAD DE RED...")
        
        # Crear etiquetas basadas en variables de calidad
        leadership_scores = []
        
        for _, user in self.features_df.iterrows():
            # Score basado en CALIDAD, no cantidad
            quality_score = 0
            
            # 50% peso: Calidad de directos
            direct_productivity = user['direct_productivity_ratio']
            direct_activations = user['direct_monthly_activations']
            
            if direct_productivity >= 0.8 and direct_activations >= 3:
                quality_score += 50  # Excelente calidad de directos
            elif direct_productivity >= 0.5 and direct_activations >= 2:
                quality_score += 35
            elif direct_productivity >= 0.3 and direct_activations >= 1:
                quality_score += 20
            elif direct_activations >= 1:
                quality_score += 10
            
            # 30% peso: Activación personal
            personal_consistency = user['personal_activation_consistency']
            personal_activations = user['personal_monthly_activations']
            
            if personal_consistency >= 0.8 and personal_activations >= 3:
                quality_score += 30  # Muy consistente personalmente
            elif personal_consistency >= 0.5 and personal_activations >= 2:
                quality_score += 20
            elif personal_activations >= 1:
                quality_score += 10
            
            # 20% peso: Calidad de red total
            network_quality = user['network_quality_score']
            productive_network = user['productive_network_size']
            
            if network_quality >= 80 and productive_network >= 10:
                quality_score += 20
            elif network_quality >= 50 and productive_network >= 5:
                quality_score += 15
            elif network_quality >= 30:
                quality_score += 10
            
            leadership_scores.append(quality_score)
        
        # Create labels based on quality score distribution
        scores = np.array(leadership_scores)
        
        print(f"📊 Estadísticas de scores de calidad:")
        print(f"   Min: {scores.min():.1f}")
        print(f"   Max: {scores.max():.1f}")
        print(f"   Mean: {scores.mean():.1f}")
        print(f"   Std: {scores.std():.1f}")
        
        # Create labels with better thresholds
        labels = []
        for score in leadership_scores:
            if score >= 70:
                labels.append(2)  # Alto - Líderes de calidad
            elif score >= 30:
                labels.append(1)  # Medio - Potencial con trabajo
            else:
                labels.append(0)  # Bajo - Necesita desarrollo
        
        self.features_df['leadership_label'] = labels
        
        print(f"📊 Distribución basada en CALIDAD DE RED:")
        print(f"   Alto (Score ≥70): {labels.count(2)} usuarios - Líderes de calidad")
        print(f"   Medio (Score 30-69): {labels.count(1)} usuarios - Potencial con trabajo")
        print(f"   Bajo (Score <30): {labels.count(0)} usuarios - Necesita desarrollo")
        
        return True
    
    def train_quality_model(self):
        """Train model with network quality variables"""
        print("🤖 Entrenando modelo con variables de CALIDAD DE RED...")
        
        # Use quality variables
        available_vars = [var for var in self.quality_variables if var in self.features_df.columns]
        
        X = self.features_df[available_vars]
        y = self.features_df['leadership_label']
        
        print(f"📊 Variables de calidad utilizadas: {len(available_vars)}")
        
        # Clean data
        print("🔧 Limpiando datos...")
        X = X.fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        print(f"✅ Datos limpios: {X.shape}")
        print(f"✅ Distribución de clases: {y.value_counts().to_dict()}")
        
        # Check if we have enough samples for each class
        if len(y.unique()) < 2:
            print("❌ Error: Solo hay una clase en los datos")
            return False
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        best_model = None
        best_score = 0
        
        for name, model in models.items():
            print(f"   Entrenando {name}...")
            model.fit(X_train_scaled, y_train)
            
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            print(f"   {name} - Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
            
            if f1 > best_score:
                best_score = f1
                best_model = model
        
        self.model = best_model
        
        # Final evaluation
        y_pred_final = self.model.predict(X_test_scaled)
        print(f"\n📊 EVALUACIÓN FINAL - MODELO DE CALIDAD DE RED:")
        print(f"   Accuracy: {accuracy_score(y_test, y_pred_final):.3f}")
        print(f"   F1-Score: {f1_score(y_test, y_pred_final, average='weighted'):.3f}")
        print(f"   Mejor modelo: {type(self.model).__name__}")
        
        # Show feature importance
        if hasattr(self.model, 'feature_importances_'):
            print(f"\n🔍 IMPORTANCIA DE VARIABLES DE CALIDAD:")
            feature_importance = pd.DataFrame({
                'variable': available_vars,
                'importancia': self.model.feature_importances_
            }).sort_values('importancia', ascending=False)
            
            print("   Top 10 variables más importantes:")
            for idx, row in feature_importance.head(10).iterrows():
                print(f"     {row['variable']}: {row['importancia']:.4f}")
        
        return True
    
    def save_quality_model(self):
        """Save the network quality model"""
        print("💾 Guardando modelo de calidad de red...")
        
        available_vars = [var for var in self.quality_variables if var in self.features_df.columns]
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': available_vars,
            'model_type': 'Network_Quality',
            'focus': 'Calidad de directos vs Cantidad',
            'key_variables': [
                'direct_monthly_activations',
                'direct_productivity_ratio', 
                'personal_activation_consistency',
                'network_quality_score'
            ],
            'training_date': datetime.now().isoformat(),
            'data_summary': {
                'total_users': len(self.features_df),
                'features_count': len(available_vars),
                'class_distribution': self.features_df['leadership_label'].value_counts().to_dict(),
                'avg_direct_productivity': self.features_df['direct_productivity_ratio'].mean(),
                'avg_monthly_activations': self.features_df['direct_monthly_activations'].mean()
            }
        }
        
        with open('../../models/mlm_leadership_model_network_quality.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        print("✅ Modelo de calidad guardado como 'models/mlm_leadership_model_network_quality.pkl'")
        
        return True
    
    def run_complete_training(self):
        """Run complete training with network quality focus"""
        print("🚀 ENTRENAMIENTO CON ENFOQUE EN CALIDAD DE RED")
        print("=" * 60)
        print("🎯 Lógica del dueño:")
        print("   - Importa MÁS la calidad que la cantidad")
        print("   - Directos que se afilian Y se activan mensualmente")
        print("   - Activación personal consistente")
        print("   - Red productiva vs red pasiva")
        print("=" * 60)
        
        # Step 1: Load data
        if not self.load_network_quality_data():
            return False
        
        # Step 2: Create labels
        if not self.create_leadership_labels():
            return False
        
        # Step 3: Train model
        if not self.train_quality_model():
            return False
        
        # Step 4: Save model
        if not self.save_quality_model():
            return False
        
        print("\n🎉 MODELO DE CALIDAD DE RED COMPLETADO!")
        print("=" * 60)
        print("✅ Beneficios del nuevo enfoque:")
        print("   - Enfoque en CALIDAD vs cantidad")
        print("   - Identifica directos que realmente trabajan")
        print("   - Considera activación mensual constante")
        print("   - Basado en lógica real del negocio MLM")
        print("=" * 60)
        
        return True

def main():
    """Main function"""
    trainer = NetworkQualityMLMTrainer()
    trainer.run_complete_training()

if __name__ == "__main__":
    main() 
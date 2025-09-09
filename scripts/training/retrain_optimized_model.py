#!/usr/bin/env python3
"""
Retrain MLM Leadership Model with Optimized Variables
Script para reentrenar el modelo eliminando variables que no aportan valor según el dueño.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.append('..')
from mongodb_connector import MongoDBConnector
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

class OptimizedMLMTrainer:
    def __init__(self):
        self.connector = MongoDBConnector()
        self.data = {}
        self.features_df = None
        self.model = None
        self.scaler = None
        
        # Variables a ELIMINAR según el dueño
        self.variables_to_remove = [
            'total_transactions',
            'total_transaction_value', 
            'avg_transaction_value',
            'points',
            'affiliation_points',
            'plan_level'
        ]
        
        # Variables OPTIMIZADAS que SÍ aportan valor
        self.optimized_variables = [
            'days_since_affiliation',    # Antigüedad en el sistema
            'network_level',             # Nivel en la jerarquía
            'children_count',            # Hijos directos (clave para MLM)
            'network_size',              # Tamaño total de red
            'total_affiliations',        # Capacidad de afiliar
            'total_affiliation_value',   # Valor generado por afiliaciones
            'avg_affiliation_value',     # Eficiencia en afiliaciones
            'affiliation_frequency',     # Frecuencia de afiliaciones
            'total_activations',         # Total activaciones
            'total_activation_value',    # Valor de activaciones
            'avg_activation_value',      # Eficiencia en activaciones
            'total_collects',            # Recolecciones realizadas
            'total_collect_value',       # Valor total recolectado
            'avg_collect_value',         # Eficiencia en recolecciones
            'engagement_score',          # Engagement con el sistema
            'growth_potential',          # Potencial de crecimiento
            'leadership_score'           # Score de liderazgo calculado
        ]
        
    def extract_real_data(self):
        """Extract real data from MongoDB"""
        print("🔍 Extrayendo datos reales de MongoDB...")
        
        if not self.connector.connect():
            print("❌ Error conectando a MongoDB")
            return False
            
        # Extract all collections
        self.data = self.connector.extract_all_data()
        
        if not self.data:
            print("❌ No se pudieron extraer datos")
            return False
            
        print(f"✅ Datos extraídos: {len(self.data)} colecciones")
        return True
    
    def create_optimized_features(self):
        """Create optimized features from real MongoDB data"""
        print("🔧 Creando features optimizadas desde datos reales...")
        print(f"❌ Eliminando variables: {self.variables_to_remove}")
        print(f"✅ Manteniendo variables: {len(self.optimized_variables)} variables clave")
        
        features = []
        
        for user_id in self.data['users']['id'].unique():
            user = self.data['users'][self.data['users']['id'] == user_id].iloc[0]
            
            # Get related data
            user_affiliations = self.data['affiliations'][self.data['affiliations']['userId'] == user_id]
            user_transactions = self.data['transactions'][self.data['transactions']['user_id'] == user_id]
            user_activations = self.data['activations'][self.data['activations']['userId'] == user_id]
            user_collects = self.data['collects'][self.data['collects']['userId'] == user_id]
            user_tree = self.data['tree'][self.data['tree']['id'] == user_id]
            
            # Calculate ONLY optimized features
            user_features = self._calculate_optimized_features(
                user, user_affiliations, user_transactions, 
                user_activations, user_collects, user_tree
            )
            
            features.append(user_features)
        
        self.features_df = pd.DataFrame(features)
        print(f"✅ Features optimizadas creadas: {len(self.features_df)} usuarios con {len(self.optimized_variables)} variables")
        return True
    
    def _calculate_optimized_features(self, user, affiliations, transactions, activations, collects, tree):
        """Calculate ONLY optimized features for a single user"""
        features = {}
        
        # Basic user features (SIN points, affiliation_points, plan_level)
        features['user_id'] = user['id']
        features['days_since_affiliation'] = self._calculate_days_since_affiliation(user)
        
        # Network features (MANTENER - son clave para MLM)
        if not tree.empty:
            tree_data = tree.iloc[0]
            features['network_level'] = self._calculate_network_level(tree_data)
            features['children_count'] = len(tree_data.get('childs', []))
            features['network_size'] = tree_data.get('network_size', 1)
        else:
            features['network_level'] = 1
            features['children_count'] = 0
            features['network_size'] = 1
        
        # Affiliation features (MANTENER - son clave para liderazgo)
        features['total_affiliations'] = len(affiliations)
        features['total_affiliation_value'] = affiliations['price'].sum() if not affiliations.empty else 0
        features['avg_affiliation_value'] = affiliations['price'].mean() if not affiliations.empty else 0
        features['affiliation_frequency'] = len(affiliations) / max(features['days_since_affiliation'], 1)
        
        # Activation features (MANTENER - indican actividad)
        features['total_activations'] = len(activations)
        features['total_activation_value'] = activations['total'].sum() if not activations.empty else 0
        features['avg_activation_value'] = activations['total'].mean() if not activations.empty else 0
        
        # Collect features (MANTENER - indican recolecciones)
        features['total_collects'] = len(collects)
        features['total_collect_value'] = collects['amount'].sum() if not collects.empty else 0
        features['avg_collect_value'] = collects['amount'].mean() if not collects.empty else 0
        
        # Calculated scores (MANTENER - son métricas clave)
        features['engagement_score'] = self._calculate_engagement_score(features)
        features['growth_potential'] = self._calculate_growth_potential(features)
        features['leadership_score'] = self._calculate_leadership_score(features)
        
        return features
    
    def _calculate_days_since_affiliation(self, user):
        """Calculate days since affiliation"""
        try:
            affiliation_date = pd.to_datetime(user.get('affiliation_date', user.get('date')))
            return (datetime.now() - affiliation_date).days
        except:
            return 30  # Default
    
    def _calculate_network_level(self, tree_data):
        """Calculate network level"""
        network_size = tree_data.get('network_size', 1)
        if network_size > 50:
            return 4
        elif network_size > 20:
            return 3
        elif network_size > 10:
            return 2
        else:
            return 1
    
    def _calculate_engagement_score(self, features):
        """Calculate engagement score (SIN transacciones)"""
        score = 0
        # Engagement basado en red y afiliaciones
        score += features['children_count'] * 15      # Más peso a hijos directos
        score += features['network_size'] * 3         # Más peso a tamaño de red
        score += features['total_affiliations'] * 12  # Más peso a afiliaciones
        score += features['affiliation_frequency'] * 150  # Más peso a frecuencia
        score += features['total_activations'] * 8    # Peso a activaciones
        return score
    
    def _calculate_growth_potential(self, features):
        """Calculate growth potential (SIN plan_level)"""
        potential = 0
        
        # Potencial basado en red
        if features['network_size'] < 10:
            potential += 60  # Mayor potencial si la red es pequeña
        elif features['network_size'] < 50:
            potential += 40
        else:
            potential += 20
        
        # Potencial basado en afiliaciones (más importante)
        if features['total_affiliations'] < 5:
            potential += 40
        elif features['total_affiliations'] < 15:
            potential += 30
        else:
            potential += 15
        
        return potential
    
    def _calculate_leadership_score(self, features):
        """Calculate leadership score (SIN points)"""
        score = 0
        
        # Liderazgo basado en red (MÁS IMPORTANTE)
        if features['network_size'] >= 20:
            score += 40  # Aumentado de 30 a 40
        elif features['network_size'] >= 10:
            score += 25  # Aumentado de 20 a 25
        elif features['network_size'] >= 5:
            score += 15  # Aumentado de 10 a 15
        
        # Liderazgo basado en afiliaciones (MÁS IMPORTANTE)
        if features['total_affiliations'] >= 10:
            score += 35  # Aumentado de 20 a 35
        elif features['total_affiliations'] >= 5:
            score += 20  # Aumentado de 12 a 20
        elif features['total_affiliations'] >= 2:
            score += 10  # Aumentado de 5 a 10
        
        # Liderazgo basado en activaciones
        if features['total_activations'] >= 10:
            score += 15
        elif features['total_activations'] >= 5:
            score += 10
        elif features['total_activations'] >= 2:
            score += 5
        
        # Engagement leadership (MÁS IMPORTANTE)
        if features['engagement_score'] >= 500:
            score += 10
        elif features['engagement_score'] >= 200:
            score += 5
        
        return score
    
    def create_leadership_labels(self):
        """Create leadership labels based on optimized data"""
        print("🏷️ Creando etiquetas de liderazgo con variables optimizadas...")
        
        leadership_scores = []
        for _, user in self.features_df.iterrows():
            score = user['leadership_score']
            leadership_scores.append(score)
        
        # Create labels based on score distribution
        scores = np.array(leadership_scores)
        
        print(f"📊 Estadísticas de scores optimizados:")
        print(f"   Min: {scores.min():.1f}")
        print(f"   Max: {scores.max():.1f}")
        print(f"   Mean: {scores.mean():.1f}")
        print(f"   Std: {scores.std():.1f}")
        
        # Create more balanced distribution
        q25 = np.percentile(scores, 25)
        q75 = np.percentile(scores, 75)
        
        labels = []
        for score in leadership_scores:
            if score >= q75:
                labels.append(2)  # Alto
            elif score >= q25:
                labels.append(1)  # Medio
            else:
                labels.append(0)  # Bajo
        
        self.features_df['leadership_label'] = labels
        
        # Show distribution
        print(f"📊 Distribución de clases optimizada:")
        print(f"   Bajo: {labels.count(0)} usuarios")
        print(f"   Medio: {labels.count(1)} usuarios")
        print(f"   Alto: {labels.count(2)} usuarios")
        
        return True
    
    def train_optimized_model(self):
        """Train the model with optimized variables"""
        print("🤖 Entrenando modelo con variables optimizadas...")
        
        # Prepare features (SOLO las variables optimizadas)
        feature_columns = [col for col in self.optimized_variables if col in self.features_df.columns]
        
        X = self.features_df[feature_columns]
        y = self.features_df['leadership_label']
        
        print(f"📊 Variables utilizadas: {len(feature_columns)}")
        print(f"   Variables: {feature_columns}")
        
        # Handle NaN values
        print("🔧 Limpiando datos...")
        X = X.fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        print(f"✅ Datos limpios: {X.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train multiple models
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
        print(f"\n📊 EVALUACIÓN FINAL - MODELO OPTIMIZADO:")
        print(f"   Accuracy: {accuracy_score(y_test, y_pred_final):.3f}")
        print(f"   F1-Score: {f1_score(y_test, y_pred_final, average='weighted'):.3f}")
        print(f"   Mejor modelo: {type(self.model).__name__}")
        print(f"   Variables utilizadas: {len(feature_columns)} (vs 23 anteriores)")
        
        # Show classification report
        print(f"\n📋 REPORTE DE CLASIFICACIÓN:")
        unique_classes = sorted(y_test.unique())
        target_names = ['Bajo', 'Medio', 'Alto']
        available_names = [target_names[i] for i in unique_classes]
        print(classification_report(y_test, y_pred_final, target_names=available_names))
        
        # Show feature importance
        if hasattr(self.model, 'feature_importances_'):
            print(f"\n🔍 IMPORTANCIA DE VARIABLES OPTIMIZADAS:")
            feature_importance = pd.DataFrame({
                'variable': feature_columns,
                'importancia': self.model.feature_importances_
            }).sort_values('importancia', ascending=False)
            
            for idx, row in feature_importance.iterrows():
                print(f"   {row['variable']}: {row['importancia']:.4f}")
        
        return True
    
    def save_optimized_model(self):
        """Save the optimized model"""
        print("💾 Guardando modelo optimizado...")
        
        feature_columns = [col for col in self.optimized_variables if col in self.features_df.columns]
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': feature_columns,
            'optimized_variables': self.optimized_variables,
            'removed_variables': self.variables_to_remove,
            'training_date': datetime.now().isoformat(),
            'data_summary': {
                'total_users': len(self.features_df),
                'features_count': len(feature_columns),
                'variables_removed': len(self.variables_to_remove),
                'class_distribution': self.features_df['leadership_label'].value_counts().to_dict()
            }
        }
        
        with open('../../models/mlm_leadership_model_optimized.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save features to CSV
        self.features_df.to_csv('../../data/mlm_features_optimized.csv', index=False)
        
        print("✅ Modelo optimizado guardado como 'models/mlm_leadership_model_optimized.pkl'")
        print("✅ Features optimizadas guardadas como 'data/mlm_features_optimized.csv'")
        
        return True
    
    def run_optimization(self):
        """Run complete optimization pipeline"""
        print("🚀 INICIANDO OPTIMIZACIÓN DE VARIABLES MLM")
        print("=" * 60)
        print(f"❌ Eliminando {len(self.variables_to_remove)} variables que no aportan")
        print(f"✅ Manteniendo {len(self.optimized_variables)} variables clave")
        print("=" * 60)
        
        # Step 1: Extract data
        if not self.extract_real_data():
            return False
        
        # Step 2: Create optimized features
        if not self.create_optimized_features():
            return False
        
        # Step 3: Create labels
        if not self.create_leadership_labels():
            return False
        
        # Step 4: Train optimized model
        if not self.train_optimized_model():
            return False
        
        # Step 5: Save optimized model
        if not self.save_optimized_model():
            return False
        
        print("\n🎉 OPTIMIZACIÓN COMPLETADA EXITOSAMENTE!")
        print("=" * 60)
        print("📊 Beneficios del modelo optimizado:")
        print("   - Menos variables (17 vs 23)")
        print("   - Variables más relevantes para liderazgo")
        print("   - Basado en criterios del dueño de la empresa")
        print("   - Entrenado con datos reales de MongoDB")
        print("=" * 60)
        return True

def main():
    """Main function"""
    trainer = OptimizedMLMTrainer()
    trainer.run_optimization()

if __name__ == "__main__":
    main() 
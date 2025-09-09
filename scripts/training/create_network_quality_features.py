#!/usr/bin/env python3
"""
Create Network Quality Features for MLM Leadership Prediction
Script para extraer variables de calidad de red basadas en directos productivos.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
sys.path.append('..')
from mongodb_connector import MongoDBConnector

class NetworkQualityAnalyzer:
    def __init__(self):
        self.connector = MongoDBConnector()
        self.data = {}
        self.features_df = None
        
    def extract_data(self):
        """Extract data from MongoDB"""
        print("🔍 Extrayendo datos para análisis de calidad de red...")
        
        if not self.connector.connect():
            print("❌ Error conectando a MongoDB")
            return False
            
        self.data = self.connector.extract_all_data()
        
        if not self.data:
            print("❌ No se pudieron extraer datos")
            return False
            
        print(f"✅ Datos extraídos: {len(self.data)} colecciones")
        return True
    
    def create_network_quality_features(self):
        """Create network quality features for each user"""
        print("🔧 Creando variables de calidad de red...")
        
        features = []
        
        for user_id in self.data['users']['id'].unique():
            user_features = self._analyze_user_network_quality(user_id)
            features.append(user_features)
        
        self.features_df = pd.DataFrame(features)
        print(f"✅ Variables de calidad creadas: {len(self.features_df)} usuarios")
        return True
    
    def _analyze_user_network_quality(self, user_id):
        """Analyze network quality for a single user"""
        user = self.data['users'][self.data['users']['id'] == user_id].iloc[0]
        
        # Get user's direct children (red de primer nivel)
        user_tree = self.data['tree'][self.data['tree']['id'] == user_id]
        direct_children_ids = []
        
        if not user_tree.empty:
            childs = user_tree.iloc[0].get('childs', [])
            direct_children_ids = childs if isinstance(childs, list) else []
        
        # Initialize features
        features = {
            'user_id': user_id,
            'total_direct_children': len(direct_children_ids)
        }
        
        # Analyze each direct child
        direct_affiliates = 0
        monthly_activating_directs = 0
        active_directs_last_month = 0
        
        for child_id in direct_children_ids:
            child_analysis = self._analyze_direct_child(child_id)
            
            if child_analysis['is_affiliated']:
                direct_affiliates += 1
            
            if child_analysis['activates_monthly']:
                monthly_activating_directs += 1
                
            if child_analysis['active_last_month']:
                active_directs_last_month += 1
        
        # Calculate network quality variables
        features.update({
            # Variables de directos productivos
            'direct_affiliates_count': direct_affiliates,
            'direct_monthly_activations': monthly_activating_directs,
            'direct_active_last_month': active_directs_last_month,
            
            # Ratios de calidad (más importantes que cantidad)
            'direct_productivity_ratio': self._safe_division(monthly_activating_directs, len(direct_children_ids)),
            'direct_affiliate_ratio': self._safe_division(direct_affiliates, len(direct_children_ids)),
            'direct_activation_ratio': self._safe_division(active_directs_last_month, len(direct_children_ids)),
            
            # Variables de activación personal
            'personal_monthly_activations': self._calculate_personal_activations(user_id),
            'personal_activation_consistency': self._calculate_activation_consistency(user_id),
            'months_activated': self._calculate_months_activated(user_id),
            
            # Variables de calidad de red total
            'productive_network_size': self._calculate_productive_network_size(user_id),
            'network_quality_score': self._calculate_network_quality_score(direct_affiliates, monthly_activating_directs, len(direct_children_ids)),
            
            # Variables tradicionales mantenidas
            'days_since_affiliation': self._calculate_days_since_affiliation(user),
            'network_level': self._calculate_network_level(user_tree.iloc[0] if not user_tree.empty else None),
            'children_count': len(direct_children_ids),
            'network_size': user_tree.iloc[0].get('network_size', 1) if not user_tree.empty else 1,
            
            # Variables de afiliaciones (mantenidas)
            'total_affiliations': len(self.data['affiliations'][self.data['affiliations']['userId'] == user_id]),
            'affiliation_frequency': self._calculate_affiliation_frequency(user_id),
            
            # Variables de activaciones personales
            'total_activations': len(self.data['activations'][self.data['activations']['userId'] == user_id]),
            
            # Variables de recolecciones
            'total_collects': len(self.data['collects'][self.data['collects']['userId'] == user_id]),
            
            # Scores calculados
            'engagement_score': 0,  # Se calculará después
            'growth_potential': 0,  # Se calculará después
            'leadership_score': 0   # Se calculará después
        })
        
        # Calculate derived scores
        features['engagement_score'] = self._calculate_engagement_score(features)
        features['growth_potential'] = self._calculate_growth_potential(features)
        features['leadership_score'] = self._calculate_leadership_score(features)
        
        return features
    
    def _analyze_direct_child(self, child_id):
        """Analyze if a direct child is productive"""
        # Check if child is affiliated
        child_user = self.data['users'][self.data['users']['id'] == child_id]
        is_affiliated = False
        if not child_user.empty:
            is_affiliated = child_user.iloc[0].get('affiliated', False)
        
        # Check monthly activations (last 3 months)
        child_activations = self.data['activations'][self.data['activations']['userId'] == child_id]
        
        activates_monthly = False
        active_last_month = False
        
        if not child_activations.empty:
            # Convert dates
            child_activations['date'] = pd.to_datetime(child_activations['date'])
            
            # Check last 3 months
            three_months_ago = datetime.now() - timedelta(days=90)
            recent_activations = child_activations[child_activations['date'] >= three_months_ago]
            
            # Check if activates monthly (at least 2 activations in 3 months)
            activates_monthly = len(recent_activations) >= 2
            
            # Check last month
            last_month = datetime.now() - timedelta(days=30)
            last_month_activations = child_activations[child_activations['date'] >= last_month]
            active_last_month = len(last_month_activations) > 0
        
        return {
            'is_affiliated': is_affiliated,
            'activates_monthly': activates_monthly,
            'active_last_month': active_last_month
        }
    
    def _calculate_personal_activations(self, user_id):
        """Calculate if user activates monthly"""
        user_activations = self.data['activations'][self.data['activations']['userId'] == user_id]
        
        if user_activations.empty:
            return 0
        
        # Convert dates
        user_activations['date'] = pd.to_datetime(user_activations['date'])
        
        # Check last 3 months
        three_months_ago = datetime.now() - timedelta(days=90)
        recent_activations = user_activations[user_activations['date'] >= three_months_ago]
        
        return len(recent_activations)
    
    def _calculate_activation_consistency(self, user_id):
        """Calculate activation consistency score"""
        user_activations = self.data['activations'][self.data['activations']['userId'] == user_id]
        
        if user_activations.empty:
            return 0
        
        # Convert dates
        user_activations['date'] = pd.to_datetime(user_activations['date'])
        
        # Check last 6 months
        six_months_ago = datetime.now() - timedelta(days=180)
        recent_activations = user_activations[user_activations['date'] >= six_months_ago]
        
        # Calculate consistency (activations per month)
        months_period = 6
        consistency_score = len(recent_activations) / months_period
        
        return min(consistency_score, 1.0)  # Max 1.0
    
    def _calculate_months_activated(self, user_id):
        """Calculate total months with activations"""
        user_activations = self.data['activations'][self.data['activations']['userId'] == user_id]
        
        if user_activations.empty:
            return 0
        
        # Convert dates and get unique months
        user_activations['date'] = pd.to_datetime(user_activations['date'])
        user_activations['year_month'] = user_activations['date'].dt.to_period('M')
        
        unique_months = user_activations['year_month'].nunique()
        return unique_months
    
    def _calculate_productive_network_size(self, user_id):
        """Calculate size of productive network (only affiliated and active users)"""
        # Get all network (not just direct children)
        user_tree = self.data['tree'][self.data['tree']['id'] == user_id]
        
        if user_tree.empty:
            return 1
        
        total_network_size = user_tree.iloc[0].get('network_size', 1)
        
        # For now, estimate productive network based on direct children quality
        # This is a simplified calculation - in production you'd analyze the entire network
        direct_children_ids = user_tree.iloc[0].get('childs', [])
        
        if not direct_children_ids:
            return 1
        
        productive_directs = 0
        for child_id in direct_children_ids:
            child_analysis = self._analyze_direct_child(child_id)
            if child_analysis['is_affiliated'] and child_analysis['activates_monthly']:
                productive_directs += 1
        
        # Estimate productive network based on direct productivity
        productivity_ratio = productive_directs / len(direct_children_ids) if direct_children_ids else 0
        estimated_productive_network = int(total_network_size * productivity_ratio)
        
        return max(estimated_productive_network, 1)
    
    def _calculate_network_quality_score(self, direct_affiliates, monthly_activating_directs, total_directs):
        """Calculate overall network quality score"""
        if total_directs == 0:
            return 0
        
        # Score based on quality ratios
        affiliate_ratio = direct_affiliates / total_directs
        activation_ratio = monthly_activating_directs / total_directs
        
        # Quality score (0-100)
        quality_score = (affiliate_ratio * 50) + (activation_ratio * 50)
        
        return quality_score
    
    def _calculate_days_since_affiliation(self, user):
        """Calculate days since affiliation"""
        try:
            affiliation_date = pd.to_datetime(user.get('affiliation_date', user.get('date')))
            return (datetime.now() - affiliation_date).days
        except:
            return 30
    
    def _calculate_network_level(self, tree_data):
        """Calculate network level"""
        if tree_data is None:
            return 1
        
        network_size = tree_data.get('network_size', 1)
        if network_size > 50:
            return 4
        elif network_size > 20:
            return 3
        elif network_size > 10:
            return 2
        else:
            return 1
    
    def _calculate_affiliation_frequency(self, user_id):
        """Calculate affiliation frequency"""
        user_affiliations = self.data['affiliations'][self.data['affiliations']['userId'] == user_id]
        user = self.data['users'][self.data['users']['id'] == user_id].iloc[0]
        
        days_since_affiliation = self._calculate_days_since_affiliation(user)
        total_affiliations = len(user_affiliations)
        
        return total_affiliations / max(days_since_affiliation, 1)
    
    def _calculate_engagement_score(self, features):
        """Calculate engagement score focused on network quality"""
        score = 0
        
        # MAYOR peso a calidad de directos
        score += features['direct_affiliates_count'] * 25      # Directos afiliados
        score += features['direct_monthly_activations'] * 30   # Directos que se activan
        score += features['direct_productivity_ratio'] * 100   # Ratio de productividad
        
        # Peso a activación personal
        score += features['personal_monthly_activations'] * 20  # Activación personal
        score += features['personal_activation_consistency'] * 50  # Consistencia personal
        
        # Peso menor a tamaño de red (cantidad)
        score += features['productive_network_size'] * 2       # Solo red productiva
        score += features['total_affiliations'] * 8           # Afiliaciones realizadas
        
        return score
    
    def _calculate_growth_potential(self, features):
        """Calculate growth potential based on network quality"""
        potential = 0
        
        # Potencial basado en calidad de directos
        if features['direct_productivity_ratio'] > 0.8:
            potential += 50  # Alta productividad de directos
        elif features['direct_productivity_ratio'] > 0.5:
            potential += 35
        elif features['direct_productivity_ratio'] > 0.2:
            potential += 20
        
        # Potencial basado en consistencia personal
        if features['personal_activation_consistency'] > 0.8:
            potential += 30
        elif features['personal_activation_consistency'] > 0.5:
            potential += 20
        
        # Potencial basado en tamaño de red productiva
        if features['productive_network_size'] < 10:
            potential += 20  # Aún puede crecer
        
        return potential
    
    def _calculate_leadership_score(self, features):
        """Calculate leadership score based on network quality"""
        score = 0
        
        # MAYOR peso a calidad de directos (60% del score)
        if features['direct_monthly_activations'] >= 5:
            score += 30  # Excelente liderazgo
        elif features['direct_monthly_activations'] >= 3:
            score += 25
        elif features['direct_monthly_activations'] >= 2:
            score += 20
        elif features['direct_monthly_activations'] >= 1:
            score += 10
        
        if features['direct_productivity_ratio'] >= 0.8:
            score += 30  # Alta calidad de liderazgo
        elif features['direct_productivity_ratio'] >= 0.5:
            score += 20
        elif features['direct_productivity_ratio'] >= 0.3:
            score += 10
        
        # Peso a activación personal (20% del score)
        if features['personal_activation_consistency'] >= 0.8:
            score += 20
        elif features['personal_activation_consistency'] >= 0.5:
            score += 10
        
        # Peso menor a red total (20% del score)
        if features['productive_network_size'] >= 20:
            score += 20
        elif features['productive_network_size'] >= 10:
            score += 15
        elif features['productive_network_size'] >= 5:
            score += 10
        
        return score
    
    def _safe_division(self, numerator, denominator):
        """Safe division to avoid division by zero"""
        return numerator / denominator if denominator > 0 else 0
    
    def save_features(self):
        """Save the network quality features"""
        print("💾 Guardando variables de calidad de red...")
        
        # Save to CSV
        output_file = '../../data/mlm_features_network_quality.csv'
        self.features_df.to_csv(output_file, index=False)
        
        print(f"✅ Variables guardadas en: {output_file}")
        
        # Show summary
        print(f"\n📊 RESUMEN DE VARIABLES DE CALIDAD:")
        print(f"   Total usuarios: {len(self.features_df)}")
        print(f"   Variables creadas: {len(self.features_df.columns)}")
        
        # Show sample statistics
        print(f"\n📈 ESTADÍSTICAS DE MUESTRA:")
        print(f"   Promedio directos totales: {self.features_df['total_direct_children'].mean():.1f}")
        print(f"   Promedio directos afiliados: {self.features_df['direct_affiliates_count'].mean():.1f}")
        print(f"   Promedio directos que se activan: {self.features_df['direct_monthly_activations'].mean():.1f}")
        print(f"   Promedio ratio productividad: {self.features_df['direct_productivity_ratio'].mean():.2f}")
        
        return True
    
    def run_analysis(self):
        """Run complete network quality analysis"""
        print("🚀 INICIANDO ANÁLISIS DE CALIDAD DE RED MLM")
        print("=" * 60)
        print("🎯 Enfoque: Calidad de directos vs Cantidad de directos")
        print("📊 Variables clave: Directos afiliados y que se activan mensualmente")
        print("=" * 60)
        
        # Step 1: Extract data
        if not self.extract_data():
            return False
        
        # Step 2: Create network quality features
        if not self.create_network_quality_features():
            return False
        
        # Step 3: Save features
        if not self.save_features():
            return False
        
        print("\n🎉 ANÁLISIS DE CALIDAD DE RED COMPLETADO!")
        print("=" * 60)
        return True

def main():
    """Main function"""
    analyzer = NetworkQualityAnalyzer()
    analyzer.run_analysis()

if __name__ == "__main__":
    main() 
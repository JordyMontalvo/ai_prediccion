#!/usr/bin/env python3
"""
Data Analyzer for MLM Leadership Prediction Model
This script analyzes the MongoDB data structure and extracts features for predicting future leaders.
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class MLMDataAnalyzer:
    def __init__(self, db_dump_path):
        self.db_dump_path = db_dump_path
        self.data = {}
        
    def load_bson_data(self):
        """Load and parse BSON data from dump files"""
        print("Loading BSON data...")
        
        # Load users data
        try:
            with open(f"{self.db_dump_path}/users.bson", 'rb') as f:
                # For now, we'll work with the metadata and create sample data
                # In production, you'd use pymongo.bson to parse BSON files
                print("Users data loaded")
        except Exception as e:
            print(f"Error loading users: {e}")
            
        # Load other collections
        collections = ['affiliations', 'transactions', 'tree', 'activations', 'collects']
        for collection in collections:
            try:
                with open(f"{self.db_dump_path}/{collection}.bson", 'rb') as f:
                    print(f"{collection.capitalize()} data loaded")
            except Exception as e:
                print(f"Error loading {collection}: {e}")
    
    def create_sample_data(self):
        """Create sample data structure based on the BSON analysis"""
        print("Creating sample data structure...")
        
        # Sample users data
        self.data['users'] = pd.DataFrame({
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'name': ['Juan Pérez', 'María García', 'Carlos López', 'Ana Rodríguez', 'Luis Martínez'],
            'email': ['juan@email.com', 'maria@email.com', 'carlos@email.com', 'ana@email.com', 'luis@email.com'],
            'parent_id': ['sponsor1', 'sponsor1', 'sponsor2', 'sponsor1', 'sponsor3'],
            'affiliate': [True, True, True, True, True],
            'activated': [True, True, True, False, True],
            'plan': ['master', 'pioneer', 'basic', 'basic', 'pioneer'],
            'affiliation_date': [
                datetime(2023, 1, 15),
                datetime(2023, 2, 20),
                datetime(2023, 3, 10),
                datetime(2023, 4, 5),
                datetime(2023, 5, 12)
            ],
            'country': ['Perú', 'Perú', 'México', 'Colombia', 'Perú'],
            'points': [1500, 800, 1200, 300, 900],
            'affiliation_points': [500, 300, 400, 100, 350]
        })
        
        # Sample affiliations data
        self.data['affiliations'] = pd.DataFrame({
            'affiliation_id': ['aff1', 'aff2', 'aff3', 'aff4', 'aff5'],
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'date': [
                datetime(2023, 1, 15),
                datetime(2023, 2, 20),
                datetime(2023, 3, 10),
                datetime(2023, 4, 5),
                datetime(2023, 5, 12)
            ],
            'products': [['product1', 'product2'], ['product1'], ['product2', 'product3'], ['product1'], ['product2']],
            'total': [150.0, 75.0, 120.0, 50.0, 90.0],
            'status': ['approved', 'approved', 'approved', 'pending', 'approved'],
            'pay_method': ['cash', 'bank', 'cash', 'bank', 'cash']
        })
        
        # Sample transactions data
        self.data['transactions'] = pd.DataFrame({
            'transaction_id': ['trans1', 'trans2', 'trans3', 'trans4', 'trans5'],
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'date': [
                datetime(2023, 1, 15),
                datetime(2023, 2, 20),
                datetime(2023, 3, 10),
                datetime(2023, 4, 5),
                datetime(2023, 5, 12)
            ],
            'type': ['affiliation_bonus', 'affiliation_bonus', 'affiliation_bonus', 'affiliation_bonus', 'affiliation_bonus'],
            'value': [25.0, 15.0, 20.0, 10.0, 18.0],
            'name': ['affiliation bonus', 'affiliation bonus', 'affiliation bonus', 'affiliation bonus', 'affiliation bonus']
        })
        
        # Sample tree data
        self.data['tree'] = pd.DataFrame({
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'parent_id': ['sponsor1', 'sponsor1', 'sponsor2', 'sponsor1', 'sponsor3'],
            'level': [1, 1, 2, 1, 2],
            'children_count': [3, 1, 2, 0, 1],
            'network_size': [15, 5, 8, 1, 3]
        })
        
        # Sample activations data
        self.data['activations'] = pd.DataFrame({
            'activation_id': ['act1', 'act2', 'act3', 'act4', 'act5'],
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'date': [
                datetime(2023, 1, 15),
                datetime(2023, 2, 20),
                datetime(2023, 3, 10),
                datetime(2023, 4, 5),
                datetime(2023, 5, 12)
            ],
            'products': [['product1', 'product2'], ['product1'], ['product2', 'product3'], ['product1'], ['product2']],
            'total': [150.0, 75.0, 120.0, 50.0, 90.0],
            'status': ['approved', 'approved', 'approved', 'pending', 'approved']
        })
        
        # Sample collects data
        self.data['collects'] = pd.DataFrame({
            'collect_id': ['col1', 'col2', 'col3', 'col4', 'col5'],
            'user_id': ['user1', 'user2', 'user3', 'user4', 'user5'],
            'date': [
                datetime(2023, 1, 15),
                datetime(2023, 2, 20),
                datetime(2023, 3, 10),
                datetime(2023, 4, 5),
                datetime(2023, 5, 12)
            ],
            'amount': [100.0, 50.0, 80.0, 25.0, 60.0],
            'status': ['approved', 'approved', 'approved', 'pending', 'approved']
        })
        
        print("Sample data created successfully!")
    
    def extract_features(self):
        """Extract features for the ML model"""
        print("Extracting features...")
        
        features = []
        
        for _, user in self.data['users'].iterrows():
            user_id = user['user_id']
            
            # Basic user features
            user_features = {
                'user_id': user_id,
                'plan_level': self._get_plan_level(user['plan']),
                'days_since_affiliation': (datetime.now() - user['affiliation_date']).days,
                'points': user['points'],
                'affiliation_points': user['affiliation_points']
            }
            
            # Network features
            tree_data = self.data['tree'][self.data['tree']['user_id'] == user_id]
            if not tree_data.empty:
                user_features.update({
                    'network_level': tree_data.iloc[0]['level'],
                    'children_count': tree_data.iloc[0]['children_count'],
                    'network_size': tree_data.iloc[0]['network_size']
                })
            else:
                user_features.update({
                    'network_level': 0,
                    'children_count': 0,
                    'network_size': 1
                })
            
            # Transaction features
            user_transactions = self.data['transactions'][self.data['transactions']['user_id'] == user_id]
            user_features.update({
                'total_transactions': len(user_transactions),
                'total_transaction_value': user_transactions['value'].sum() if not user_transactions.empty else 0,
                'avg_transaction_value': user_transactions['value'].mean() if not user_transactions.empty else 0
            })
            
            # Affiliation features
            user_affiliations = self.data['affiliations'][self.data['affiliations']['user_id'] == user_id]
            user_features.update({
                'total_affiliations': len(user_affiliations),
                'total_affiliation_value': user_affiliations['total'].sum() if not user_affiliations.empty else 0,
                'avg_affiliation_value': user_affiliations['total'].mean() if not user_affiliations.empty else 0,
                'affiliation_frequency': len(user_affiliations) / max(1, user_features['days_since_affiliation'])
            })
            
            # Activation features
            user_activations = self.data['activations'][self.data['activations']['user_id'] == user_id]
            user_features.update({
                'total_activations': len(user_activations),
                'total_activation_value': user_activations['total'].sum() if not user_activations.empty else 0,
                'avg_activation_value': user_activations['total'].mean() if not user_activations.empty else 0
            })
            
            # Collect features
            user_collects = self.data['collects'][self.data['collects']['user_id'] == user_id]
            user_features.update({
                'total_collects': len(user_collects),
                'total_collect_value': user_collects['amount'].sum() if not user_collects.empty else 0,
                'avg_collect_value': user_collects['amount'].mean() if not user_collects.empty else 0
            })
            
            # Engagement features
            user_features.update({
                'engagement_score': self._calculate_engagement_score(user_features),
                'growth_potential': self._calculate_growth_potential(user_features)
            })
            
            features.append(user_features)
        
        self.features_df = pd.DataFrame(features)
        print(f"Features extracted: {len(self.features_df)} users with {len(self.features_df.columns)} features")
        return self.features_df
    
    def _get_plan_level(self, plan):
        """Convert plan names to numeric levels"""
        plan_levels = {
            'basic': 1,
            'pioneer': 2,
            'master': 3,
            'diamond': 4,
            'crown': 5
        }
        return plan_levels.get(plan.lower(), 1)
    
    def _calculate_engagement_score(self, features):
        """Calculate engagement score based on various metrics"""
        score = 0
        
        # Network engagement
        score += features['children_count'] * 10
        score += features['network_size'] * 2
        
        # Transaction engagement
        score += features['total_transactions'] * 5
        score += features['total_transaction_value'] * 0.1
        
        # Affiliation engagement
        score += features['total_affiliations'] * 8
        score += features['affiliation_frequency'] * 100
        
        # Activation engagement
        score += features['total_activations'] * 6
        
        return score
    
    def _calculate_growth_potential(self, features):
        """Calculate growth potential score"""
        potential = 0
        
        # Network growth potential
        if features['network_size'] < 10:
            potential += 50
        elif features['network_size'] < 50:
            potential += 30
        else:
            potential += 10
        
        # Activity growth potential
        if features['total_transactions'] < 5:
            potential += 40
        elif features['total_transactions'] < 20:
            potential += 25
        else:
            potential += 10
        
        # Plan growth potential
        if features['plan_level'] < 3:
            potential += 30
        else:
            potential += 10
        
        return potential
    
    def create_leadership_labels(self):
        """Create leadership labels based on business rules"""
        print("Creating leadership labels...")
        
        # Define leadership criteria
        leadership_scores = []
        
        for _, user in self.features_df.iterrows():
            score = 0
            
            # Network leadership indicators
            if user['network_size'] >= 20:
                score += 30
            elif user['network_size'] >= 10:
                score += 20
            elif user['network_size'] >= 5:
                score += 10
            
            # Transaction leadership indicators
            if user['total_transactions'] >= 15:
                score += 25
            elif user['total_transactions'] >= 8:
                score += 15
            elif user['total_transactions'] >= 3:
                score += 8
            
            # Affiliation leadership indicators
            if user['total_affiliations'] >= 10:
                score += 20
            elif user['total_affiliations'] >= 5:
                score += 12
            elif user['total_affiliations'] >= 2:
                score += 6
            
            # Engagement leadership indicators
            if user['engagement_score'] >= 500:
                score += 15
            elif user['engagement_score'] >= 200:
                score += 10
            elif user['engagement_score'] >= 100:
                score += 5
            
            # Growth potential indicators
            if user['growth_potential'] >= 80:
                score += 10
            elif user['growth_potential'] >= 60:
                score += 7
            elif user['growth_potential'] >= 40:
                score += 4
            
            leadership_scores.append(score)
        
        # Create leadership labels (0: Low, 1: Medium, 2: High)
        self.features_df['leadership_score'] = leadership_scores
        self.features_df['leadership_label'] = pd.cut(
            leadership_scores, 
            bins=[-1, 40, 70, 100], 
            labels=[0, 1, 2]
        )
        
        print("Leadership labels created!")
        print(f"Leadership distribution: {self.features_df['leadership_label'].value_counts().to_dict()}")
        
        return self.features_df
    
    def save_features(self, filename='mlm_features.csv'):
        """Save extracted features to CSV"""
        if hasattr(self, 'features_df'):
            self.features_df.to_csv(filename, index=False)
            print(f"Features saved to {filename}")
        else:
            print("No features to save. Run extract_features() first.")
    
    def get_feature_summary(self):
        """Get summary of extracted features"""
        if hasattr(self, 'features_df'):
            print("\n=== FEATURE SUMMARY ===")
            print(f"Total users: {len(self.features_df)}")
            print(f"Total features: {len(self.features_df.columns)}")
            print("\nFeature columns:")
            for col in self.features_df.columns:
                print(f"  - {col}")
            
            print("\nNumeric features statistics:")
            numeric_cols = self.features_df.select_dtypes(include=[np.number]).columns
            print(self.features_df[numeric_cols].describe())
            
            if 'leadership_label' in self.features_df.columns:
                print("\nLeadership label distribution:")
                print(self.features_df['leadership_label'].value_counts())
        else:
            print("No features available. Run extract_features() first.")

def main():
    """Main function to run the data analysis"""
    print("=== MLM Leadership Prediction - Data Analyzer ===\n")
    
    # Initialize analyzer
    analyzer = MLMDataAnalyzer('/home/saywite/Documents/sifrah/db/dump/sifrah')
    
    # Load data (for now, create sample data)
    analyzer.load_bson_data()
    analyzer.create_sample_data()
    
    # Extract features
    features_df = analyzer.extract_features()
    
    # Create leadership labels
    labeled_df = analyzer.create_leadership_labels()
    
    # Save features
    analyzer.save_features()
    
    # Show summary
    analyzer.get_feature_summary()
    
    print("\n=== Analysis Complete ===")
    print("Next steps:")
    print("1. Install required packages: pip install -r requirements.txt")
    print("2. Run the ML model training script")
    print("3. Evaluate model performance")

if __name__ == "__main__":
    main() 
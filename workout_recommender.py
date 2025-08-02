import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import json
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class WorkoutRecommender:
    """
    Advanced Workout Plan Recommender System
    
    Uses machine learning to recommend personalized workout plans based on:
    - User goals (weight loss, muscle gain, endurance, strength)
    - Past workout history and preferences
    - Physical limitations and injuries
    - Fitness level and experience
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.goal_encoder = LabelEncoder()
        self.injury_encoder = LabelEncoder()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.workout_database = self._initialize_workout_database()
        self.user_profiles = []
        self.is_trained = False
        
    def _initialize_workout_database(self) -> Dict:
        """Initialize comprehensive workout database"""
        return {
            'strength_training': {
                'beginner': {
                    'upper_body': [
                        {'name': 'Push-ups', 'sets': 3, 'reps': '8-12', 'rest': 60, 'equipment': 'bodyweight'},
                        {'name': 'Assisted Pull-ups', 'sets': 3, 'reps': '5-8', 'rest': 90, 'equipment': 'resistance_band'},
                        {'name': 'Dumbbell Chest Press', 'sets': 3, 'reps': '10-12', 'rest': 60, 'equipment': 'dumbbells'},
                        {'name': 'Seated Row', 'sets': 3, 'reps': '10-12', 'rest': 60, 'equipment': 'resistance_band'}
                    ],
                    'lower_body': [
                        {'name': 'Bodyweight Squats', 'sets': 3, 'reps': '12-15', 'rest': 60, 'equipment': 'bodyweight'},
                        {'name': 'Glute Bridges', 'sets': 3, 'reps': '12-15', 'rest': 45, 'equipment': 'bodyweight'},
                        {'name': 'Lunges', 'sets': 3, 'reps': '10 each leg', 'rest': 60, 'equipment': 'bodyweight'},
                        {'name': 'Calf Raises', 'sets': 3, 'reps': '15-20', 'rest': 45, 'equipment': 'bodyweight'}
                    ],
                    'core': [
                        {'name': 'Plank', 'sets': 3, 'reps': '30-45 sec', 'rest': 60, 'equipment': 'bodyweight'},
                        {'name': 'Dead Bug', 'sets': 3, 'reps': '10 each side', 'rest': 45, 'equipment': 'bodyweight'},
                        {'name': 'Modified Bicycle Crunches', 'sets': 3, 'reps': '12-15', 'rest': 45, 'equipment': 'bodyweight'}
                    ]
                },
                'intermediate': {
                    'upper_body': [
                        {'name': 'Bench Press', 'sets': 4, 'reps': '8-10', 'rest': 90, 'equipment': 'barbell'},
                        {'name': 'Pull-ups', 'sets': 4, 'reps': '6-10', 'rest': 90, 'equipment': 'pull_up_bar'},
                        {'name': 'Overhead Press', 'sets': 4, 'reps': '8-10', 'rest': 90, 'equipment': 'barbell'},
                        {'name': 'Bent-over Row', 'sets': 4, 'reps': '8-10', 'rest': 90, 'equipment': 'barbell'}
                    ],
                    'lower_body': [
                        {'name': 'Barbell Squats', 'sets': 4, 'reps': '8-10', 'rest': 120, 'equipment': 'barbell'},
                        {'name': 'Romanian Deadlifts', 'sets': 4, 'reps': '8-10', 'rest': 120, 'equipment': 'barbell'},
                        {'name': 'Bulgarian Split Squats', 'sets': 3, 'reps': '10 each leg', 'rest': 90, 'equipment': 'dumbbells'},
                        {'name': 'Hip Thrusts', 'sets': 4, 'reps': '10-12', 'rest': 90, 'equipment': 'barbell'}
                    ],
                    'core': [
                        {'name': 'Hanging Leg Raises', 'sets': 3, 'reps': '8-12', 'rest': 60, 'equipment': 'pull_up_bar'},
                        {'name': 'Russian Twists', 'sets': 3, 'reps': '20-30', 'rest': 60, 'equipment': 'medicine_ball'},
                        {'name': 'Plank Variations', 'sets': 3, 'reps': '45-60 sec', 'rest': 60, 'equipment': 'bodyweight'}
                    ]
                },
                'advanced': {
                    'upper_body': [
                        {'name': 'Weighted Pull-ups', 'sets': 5, 'reps': '5-8', 'rest': 120, 'equipment': 'weight_belt'},
                        {'name': 'Incline Barbell Press', 'sets': 5, 'reps': '6-8', 'rest': 120, 'equipment': 'barbell'},
                        {'name': 'Weighted Dips', 'sets': 4, 'reps': '8-10', 'rest': 90, 'equipment': 'weight_belt'},
                        {'name': 'T-Bar Row', 'sets': 4, 'reps': '8-10', 'rest': 90, 'equipment': 'barbell'}
                    ],
                    'lower_body': [
                        {'name': 'Front Squats', 'sets': 5, 'reps': '6-8', 'rest': 150, 'equipment': 'barbell'},
                        {'name': 'Sumo Deadlifts', 'sets': 5, 'reps': '5-6', 'rest': 150, 'equipment': 'barbell'},
                        {'name': 'Walking Lunges', 'sets': 4, 'reps': '12 each leg', 'rest': 90, 'equipment': 'dumbbells'},
                        {'name': 'Single-leg RDL', 'sets': 3, 'reps': '8 each leg', 'rest': 90, 'equipment': 'dumbbells'}
                    ]
                }
            },
            'cardio': {
                'beginner': [
                    {'name': 'Walking', 'duration': '20-30 min', 'intensity': 'moderate', 'equipment': 'none'},
                    {'name': 'Stationary Bike', 'duration': '15-25 min', 'intensity': 'low-moderate', 'equipment': 'bike'},
                    {'name': 'Swimming', 'duration': '20-30 min', 'intensity': 'low-moderate', 'equipment': 'pool'}
                ],
                'intermediate': [
                    {'name': 'Jogging', 'duration': '25-35 min', 'intensity': 'moderate', 'equipment': 'none'},
                    {'name': 'HIIT Circuit', 'duration': '20-25 min', 'intensity': 'high', 'equipment': 'bodyweight'},
                    {'name': 'Rowing', 'duration': '20-30 min', 'intensity': 'moderate-high', 'equipment': 'rowing_machine'}
                ],
                'advanced': [
                    {'name': 'Running', 'duration': '35-45 min', 'intensity': 'moderate-high', 'equipment': 'none'},
                    {'name': 'Advanced HIIT', 'duration': '25-30 min', 'intensity': 'very_high', 'equipment': 'various'},
                    {'name': 'Cycling Intervals', 'duration': '30-40 min', 'intensity': 'high', 'equipment': 'bike'}
                ]
            },
            'flexibility': {
                'all_levels': [
                    {'name': 'Dynamic Warm-up', 'duration': '10-15 min', 'type': 'mobility'},
                    {'name': 'Static Stretching', 'duration': '15-20 min', 'type': 'flexibility'},
                    {'name': 'Yoga Flow', 'duration': '20-30 min', 'type': 'mobility_flexibility'},
                    {'name': 'Foam Rolling', 'duration': '10-15 min', 'type': 'recovery'}
                ]
            },
            'injury_modifications': {
                'knee_injury': {
                    'avoid': ['lunges', 'deep_squats', 'jumping'],
                    'alternatives': ['wall_sits', 'leg_extensions', 'swimming']
                },
                'back_injury': {
                    'avoid': ['deadlifts', 'overhead_press', 'sit_ups'],
                    'alternatives': ['supported_rows', 'planks', 'bird_dogs']
                },
                'shoulder_injury': {
                    'avoid': ['overhead_press', 'pull_ups', 'bench_press'],
                    'alternatives': ['chest_fly', 'lateral_raises', 'face_pulls']
                }
            }
        }
    
    def add_user_profile(self, user_data: Dict) -> None:
        """Add a user profile to the training dataset"""
        self.user_profiles.append(user_data)
    
    def _encode_user_features(self, user_data: Dict) -> np.ndarray:
        """Convert user attributes to numerical features for ML model"""
        features = []
        
        # Basic demographics and fitness level
        features.append(user_data.get('age', 30))
        features.append(1 if user_data.get('gender') == 'male' else 0)
        features.append(user_data.get('fitness_level', 1))  # 1-5 scale
        features.append(user_data.get('experience_years', 0))
        
        # Goals (one-hot encoded)
        goals = ['weight_loss', 'muscle_gain', 'endurance', 'strength', 'general_fitness']
        user_goals = user_data.get('goals', [])
        for goal in goals:
            features.append(1 if goal in user_goals else 0)
        
        # Available time and frequency
        features.append(user_data.get('available_time_per_session', 60))  # minutes
        features.append(user_data.get('sessions_per_week', 3))
        
        # Equipment availability
        equipment_types = ['bodyweight', 'dumbbells', 'barbell', 'gym_access', 'home_equipment']
        user_equipment = user_data.get('available_equipment', [])
        for equipment in equipment_types:
            features.append(1 if equipment in user_equipment else 0)
        
        # Injury considerations
        common_injuries = ['knee_injury', 'back_injury', 'shoulder_injury']
        user_injuries = user_data.get('injuries', [])
        for injury in common_injuries:
            features.append(1 if injury in user_injuries else 0)
        
        # Past workout preferences
        workout_types = ['strength_training', 'cardio', 'flexibility', 'sports']
        user_preferences = user_data.get('preferred_workout_types', [])
        for workout_type in workout_types:
            features.append(1 if workout_type in user_preferences else 0)
        
        return np.array(features)

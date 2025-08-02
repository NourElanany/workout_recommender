import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import json
from typing import Dict, List, Any

class CompleteWorkoutRecommender:
    """
    Complete Workout Plan Recommender System
    
    Uses machine learning to recommend personalized workout plans based on:
    - User goals, fitness level, experience
    - Available equipment and time constraints
    - Physical limitations and injuries
    - Past workout preferences
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.workout_database = self._initialize_workout_database()
        self.user_profiles = []
        self.is_trained = False
        self._generate_synthetic_profiles()
        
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
                        {'name': 'Walking Lunges', 'sets': 4, 'reps': '12 each leg', 'rest': 90, 'equipment': 'dumbbells'}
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
    
    def _generate_synthetic_profiles(self) -> None:
        """Generate synthetic user profiles for model training"""
        synthetic_profiles = [
            {
                'age': 25, 'gender': 'female', 'fitness_level': 2, 'experience_years': 1,
                'goals': ['weight_loss', 'general_fitness'], 'primary_goal': 'weight_loss',
                'available_time_per_session': 45, 'sessions_per_week': 4,
                'available_equipment': ['bodyweight', 'dumbbells'], 'injuries': [],
                'preferred_workout_types': ['cardio', 'strength_training']
            },
            {
                'age': 35, 'gender': 'male', 'fitness_level': 4, 'experience_years': 5,
                'goals': ['muscle_gain', 'strength'], 'primary_goal': 'muscle_gain',
                'available_time_per_session': 75, 'sessions_per_week': 5,
                'available_equipment': ['gym_access', 'barbell', 'dumbbells'], 'injuries': [],
                'preferred_workout_types': ['strength_training']
            },
            {
                'age': 45, 'gender': 'female', 'fitness_level': 3, 'experience_years': 2,
                'goals': ['endurance', 'general_fitness'], 'primary_goal': 'endurance',
                'available_time_per_session': 60, 'sessions_per_week': 4,
                'available_equipment': ['bodyweight', 'home_equipment'], 'injuries': ['knee_injury'],
                'preferred_workout_types': ['cardio', 'flexibility']
            },
            {
                'age': 28, 'gender': 'male', 'fitness_level': 5, 'experience_years': 8,
                'goals': ['strength', 'muscle_gain'], 'primary_goal': 'strength',
                'available_time_per_session': 90, 'sessions_per_week': 6,
                'available_equipment': ['gym_access', 'barbell', 'dumbbells'], 'injuries': [],
                'preferred_workout_types': ['strength_training']
            },
            {
                'age': 55, 'gender': 'male', 'fitness_level': 2, 'experience_years': 0,
                'goals': ['general_fitness', 'weight_loss'], 'primary_goal': 'general_fitness',
                'available_time_per_session': 30, 'sessions_per_week': 3,
                'available_equipment': ['bodyweight'], 'injuries': ['back_injury'],
                'preferred_workout_types': ['flexibility', 'cardio']
            }
        ]
        
        self.user_profiles.extend(synthetic_profiles)
    
    def _encode_user_features(self, user_data: Dict) -> np.ndarray:
        """Convert user attributes to numerical features"""
        features = []
        
        # Basic demographics
        features.append(user_data.get('age', 30))
        features.append(1 if user_data.get('gender') == 'male' else 0)
        features.append(user_data.get('fitness_level', 1))
        features.append(user_data.get('experience_years', 0))
        
        # Goals (one-hot encoded)
        goals = ['weight_loss', 'muscle_gain', 'endurance', 'strength', 'general_fitness']
        user_goals = user_data.get('goals', [])
        for goal in goals:
            features.append(1 if goal in user_goals else 0)
        
        # Time and frequency
        features.append(user_data.get('available_time_per_session', 60))
        features.append(user_data.get('sessions_per_week', 3))
        
        # Equipment
        equipment_types = ['bodyweight', 'dumbbells', 'barbell', 'gym_access', 'home_equipment']
        user_equipment = user_data.get('available_equipment', [])
        for equipment in equipment_types:
            features.append(1 if equipment in user_equipment else 0)
        
        # Injuries
        common_injuries = ['knee_injury', 'back_injury', 'shoulder_injury']
        user_injuries = user_data.get('injuries', [])
        for injury in common_injuries:
            features.append(1 if injury in user_injuries else 0)
        
        return np.array(features)
    
    def train_model(self) -> None:
        """Train the ML model"""
        X = []
        y = []
        
        for profile in self.user_profiles:
            features = self._encode_user_features(profile)
            X.append(features)
            
            primary_goal = profile.get('primary_goal', 'general_fitness')
            goal_mapping = {
                'weight_loss': 0, 'muscle_gain': 1, 'endurance': 2,
                'strength': 3, 'general_fitness': 4
            }
            y.append(goal_mapping.get(primary_goal, 4))
        
        X = np.array(X)
        y = np.array(y)
        
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        print("✅ Model trained successfully!")
    
    def recommend_workout_plan(self, user_data: Dict) -> Dict:
        """Generate personalized workout recommendation"""
        if not self.is_trained:
            self.train_model()
        
        # Predict workout focus
        user_features = self._encode_user_features(user_data)
        user_features_scaled = self.scaler.transform([user_features])
        predicted_category = self.model.predict(user_features_scaled)[0]
        
        category_mapping = {
            0: 'weight_loss', 1: 'muscle_gain', 2: 'endurance',
            3: 'strength', 4: 'general_fitness'
        }
        
        primary_focus = category_mapping[predicted_category]
        confidence = float(max(self.model.predict_proba(user_features_scaled)[0]))
        
        # Generate workout plan
        workout_plan = self._create_personalized_plan(user_data, primary_focus)
        recommendations = self._generate_recommendations(user_data, primary_focus)
        
        return {
            'user_profile': user_data,
            'predicted_focus': primary_focus,
            'confidence': confidence,
            'workout_plan': workout_plan,
            'recommendations': recommendations
        }
    
    def _create_personalized_plan(self, user_data: Dict, focus: str) -> Dict:
        """Create detailed workout plan"""
        fitness_level = self._determine_fitness_level(user_data)
        equipment = user_data.get('available_equipment', ['bodyweight'])
        injuries = user_data.get('injuries', [])
        sessions = user_data.get('sessions_per_week', 3)
        time = user_data.get('available_time_per_session', 60)
        
        plan = {}
        
        if focus == 'weight_loss':
            # Cardio emphasis
            for i in range(sessions):
                day_name = f"Day {i+1}"
                if i < sessions - 1:  # Cardio days
                    exercises = self.workout_database['cardio'][fitness_level]
                    plan[day_name] = {
                        'focus': 'Cardio + Fat Burn',
                        'duration': f"{time} minutes",
                        'exercises': self._select_exercises(exercises, equipment, injuries)
                    }
                else:  # Strength day
                    exercises = (self.workout_database['strength_training'][fitness_level]['upper_body'] + 
                               self.workout_database['strength_training'][fitness_level]['core'])
                    plan[day_name] = {
                        'focus': 'Strength Training',
                        'duration': f"{time} minutes",
                        'exercises': self._select_exercises(exercises, equipment, injuries)
                    }
        
        elif focus == 'muscle_gain':
            # Strength emphasis
            body_parts = ['upper_body', 'lower_body'] * 3
            for i in range(sessions):
                day_name = f"Day {i+1}"
                body_part = body_parts[i % len(body_parts)]
                exercises = self.workout_database['strength_training'][fitness_level][body_part]
                
                plan[day_name] = {
                    'focus': f"{body_part.replace('_', ' ').title()} Strength",
                    'duration': f"{time} minutes",
                    'exercises': self._select_exercises(exercises, equipment, injuries)
                }
        
        elif focus == 'endurance':
            # Cardio focus
            for i in range(sessions):
                day_name = f"Day {i+1}"
                exercises = self.workout_database['cardio'][fitness_level]
                plan[day_name] = {
                    'focus': 'Endurance Training',
                    'duration': f"{time} minutes",
                    'exercises': self._select_exercises(exercises, equipment, injuries)
                }
        
        elif focus == 'strength':
            # Heavy strength focus
            body_parts = ['upper_body', 'lower_body'] * 3
            for i in range(sessions):
                day_name = f"Day {i+1}"
                body_part = body_parts[i % len(body_parts)]
                exercises = self.workout_database['strength_training'][fitness_level][body_part]
                
                plan[day_name] = {
                    'focus': f"{body_part.replace('_', ' ').title()} Strength",
                    'duration': f"{time} minutes",
                    'exercises': self._select_exercises(exercises, equipment, injuries)
                }
        
        else:  # general_fitness
            # Balanced approach
            workout_types = ['cardio', 'upper_body', 'lower_body', 'flexibility']
            for i in range(sessions):
                day_name = f"Day {i+1}"
                workout_type = workout_types[i % len(workout_types)]
                
                if workout_type == 'cardio':
                    exercises = self.workout_database['cardio'][fitness_level]
                elif workout_type in ['upper_body', 'lower_body']:
                    exercises = self.workout_database['strength_training'][fitness_level][workout_type]
                else:
                    exercises = self.workout_database['flexibility']['all_levels']
                
                plan[day_name] = {
                    'focus': workout_type.replace('_', ' ').title(),
                    'duration': f"{time} minutes",
                    'exercises': self._select_exercises(exercises, equipment, injuries)
                }
        
        return plan
    
    def _determine_fitness_level(self, user_data: Dict) -> str:
        """Determine fitness level category"""
        level = user_data.get('fitness_level', 1)
        if level <= 2:
            return 'beginner'
        elif level <= 4:
            return 'intermediate'
        else:
            return 'advanced'
    
    def _select_exercises(self, exercises: List, equipment: List, injuries: List) -> List:
        """Select appropriate exercises based on constraints"""
        filtered = []
        
        for exercise in exercises:
            # Check equipment
            exercise_equipment = exercise.get('equipment', 'bodyweight')
            if exercise_equipment in equipment or exercise_equipment in ['bodyweight', 'none']:
                
                # Check injuries
                is_safe = True
                exercise_name = exercise['name'].lower()
                
                for injury in injuries:
                    if injury in self.workout_database['injury_modifications']:
                        avoid_list = self.workout_database['injury_modifications'][injury]['avoid']
                        for avoid in avoid_list:
                            if avoid.lower() in exercise_name:
                                is_safe = False
                                break
                
                if is_safe:
                    filtered.append(exercise)
        
        return filtered[:6]  # Limit to 6 exercises per session
    
    def _generate_recommendations(self, user_data: Dict, focus: str) -> List[str]:
        """Generate personalized tips"""
        recommendations = []
        
        if focus == 'weight_loss':
            recommendations.extend([
                "🔥 Focus on maintaining a caloric deficit",
                "⚡ Include HIIT for maximum calorie burn",
                "📊 Track progress with measurements, not just weight",
                "💧 Stay hydrated throughout your workouts"
            ])
        elif focus == 'muscle_gain':
            recommendations.extend([
                "🥩 Ensure adequate protein (0.8-1g per lb bodyweight)",
                "📈 Progressive overload is key",
                "😴 Get 7-9 hours of quality sleep",
                "💪 Focus on compound movements"
            ])
        elif focus == 'endurance':
            recommendations.extend([
                "🏃 Build aerobic base with moderate intensity",
                "⚡ Include interval training",
                "💧 Stay properly hydrated",
                "📊 Gradually increase volume by 10% weekly"
            ])
        elif focus == 'strength':
            recommendations.extend([
                "🏋️ Focus on compound movements",
                "⏱️ Rest 2-3 minutes between heavy sets",
                "📈 Track lifts for progressive overload",
                "👨‍🏫 Consider working with a trainer"
            ])
        
        # Injury-specific advice
        injuries = user_data.get('injuries', [])
        for injury in injuries:
            if injury == 'knee_injury':
                recommendations.append("🦵 Focus on low-impact exercises")
            elif injury == 'back_injury':
                recommendations.append("🧘 Prioritize core strengthening")
            elif injury == 'shoulder_injury':
                recommendations.append("🤲 Work on shoulder mobility first")
        
        return recommendations
    
    def format_recommendation(self, recommendation: Dict) -> str:
        """Format recommendation as readable text"""
        user = recommendation['user_profile']
        focus = recommendation['predicted_focus']
        confidence = recommendation['confidence']
        plan = recommendation['workout_plan']
        tips = recommendation['recommendations']
        
        output = f"""
🏋️ PERSONALIZED WORKOUT PLAN RECOMMENDATION
{'='*50}

👤 USER PROFILE:
   • Age: {user.get('age', 'N/A')}
   • Gender: {user.get('gender', 'N/A').title()}
   • Fitness Level: {user.get('fitness_level', 'N/A')}/5
   • Experience: {user.get('experience_years', 0)} years
   • Goals: {', '.join(user.get('goals', []))}
   • Sessions/Week: {user.get('sessions_per_week', 3)}
   • Time/Session: {user.get('available_time_per_session', 60)} minutes
   • Equipment: {', '.join(user.get('available_equipment', []))}
   • Injuries: {', '.join(user.get('injuries', [])) if user.get('injuries') else 'None'}

🎯 AI PREDICTION:
   • Primary Focus: {focus.replace('_', ' ').title()}
   • Confidence: {confidence:.1%}

📅 WEEKLY WORKOUT PLAN:
"""
        
        for day, details in plan.items():
            output += f"\n   {day}: {details['focus']} ({details['duration']})\n"
            for i, exercise in enumerate(details['exercises'][:4], 1):
                if 'sets' in exercise:
                    output += f"      {i}. {exercise['name']} - {exercise['sets']} sets × {exercise['reps']}\n"
                else:
                    output += f"      {i}. {exercise['name']} - {exercise.get('duration', 'As prescribed')}\n"
        
        output += f"\n💡 PERSONALIZED RECOMMENDATIONS:\n"
        for tip in tips:
            output += f"   • {tip}\n"
        
        return output

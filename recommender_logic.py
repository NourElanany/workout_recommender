from workout_recommender import WorkoutRecommender
import numpy as np
from typing import Dict, List

class WorkoutRecommenderLogic(WorkoutRecommender):
    """Extended logic for workout recommendations"""
    
    def train_model(self) -> None:
        """Train the recommendation model using user profiles"""
        if len(self.user_profiles) < 10:
            print("Warning: Limited training data. Adding synthetic profiles for better recommendations.")
            self._generate_synthetic_profiles()
        
        # Prepare training data
        X = []
        y = []
        
        for profile in self.user_profiles:
            features = self._encode_user_features(profile)
            X.append(features)
            
            # Create target based on primary goal
            primary_goal = profile.get('primary_goal', 'general_fitness')
            goal_mapping = {
                'weight_loss': 0,
                'muscle_gain': 1,
                'endurance': 2,
                'strength': 3,
                'general_fitness': 4
            }
            y.append(goal_mapping.get(primary_goal, 4))
        
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_trained = True
        print("Model trained successfully!")
    
    def _generate_synthetic_profiles(self) -> None:
        """Generate synthetic user profiles for better model training"""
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
            },
            {
                'age': 30, 'gender': 'female', 'fitness_level': 3, 'experience_years': 3,
                'goals': ['strength', 'general_fitness'], 'primary_goal': 'strength',
                'available_time_per_session': 60, 'sessions_per_week': 4,
                'available_equipment': ['gym_access', 'dumbbells'], 'injuries': [],
                'preferred_workout_types': ['strength_training', 'flexibility']
            },
            {
                'age': 22, 'gender': 'male', 'fitness_level': 1, 'experience_years': 0,
                'goals': ['muscle_gain', 'general_fitness'], 'primary_goal': 'muscle_gain',
                'available_time_per_session': 50, 'sessions_per_week': 3,
                'available_equipment': ['bodyweight', 'dumbbells'], 'injuries': [],
                'preferred_workout_types': ['strength_training']
            },
            {
                'age': 40, 'gender': 'female', 'fitness_level': 4, 'experience_years': 6,
                'goals': ['endurance', 'weight_loss'], 'primary_goal': 'endurance',
                'available_time_per_session': 70, 'sessions_per_week': 5,
                'available_equipment': ['gym_access', 'bodyweight'], 'injuries': [],
                'preferred_workout_types': ['cardio', 'strength_training']
            }
        ]
        
        for profile in synthetic_profiles:
            self.user_profiles.append(profile)
    
    def recommend_workout_plan(self, user_data: Dict) -> Dict:
        """Generate personalized workout plan recommendation"""
        if not self.is_trained:
            self.train_model()
        
        # Get user features and predict workout category
        user_features = self._encode_user_features(user_data)
        user_features_scaled = self.scaler.transform([user_features])
        predicted_category = self.model.predict(user_features_scaled)[0]
        
        # Map prediction to workout focus
        category_mapping = {
            0: 'weight_loss',
            1: 'muscle_gain', 
            2: 'endurance',
            3: 'strength',
            4: 'general_fitness'
        }
        
        primary_focus = category_mapping[predicted_category]
        
        # Generate personalized workout plan
        workout_plan = self._create_personalized_plan(user_data, primary_focus)
        
        return {
            'user_profile': user_data,
            'predicted_focus': primary_focus,
            'confidence': float(max(self.model.predict_proba(user_features_scaled)[0])),
            'workout_plan': workout_plan,
            'recommendations': self._generate_recommendations(user_data, primary_focus)
        }
    
    def _create_personalized_plan(self, user_data: Dict, focus: str) -> Dict:
        """Create a detailed workout plan based on user attributes and focus"""
        fitness_level = self._determine_fitness_level(user_data)
        available_equipment = user_data.get('available_equipment', ['bodyweight'])
        injuries = user_data.get('injuries', [])
        sessions_per_week = user_data.get('sessions_per_week', 3)
        time_per_session = user_data.get('available_time_per_session', 60)
        
        # Create weekly plan structure
        weekly_plan = {}
        
        if focus == 'weight_loss':
            weekly_plan = self._create_weight_loss_plan(fitness_level, sessions_per_week, time_per_session, available_equipment, injuries)
        elif focus == 'muscle_gain':
            weekly_plan = self._create_muscle_gain_plan(fitness_level, sessions_per_week, time_per_session, available_equipment, injuries)
        elif focus == 'endurance':
            weekly_plan = self._create_endurance_plan(fitness_level, sessions_per_week, time_per_session, available_equipment, injuries)
        elif focus == 'strength':
            weekly_plan = self._create_strength_plan(fitness_level, sessions_per_week, time_per_session, available_equipment, injuries)
        else:  # general_fitness
            weekly_plan = self._create_general_fitness_plan(fitness_level, sessions_per_week, time_per_session, available_equipment, injuries)
        
        return weekly_plan
    
    def _determine_fitness_level(self, user_data: Dict) -> str:
        """Determine user's fitness level category"""
        level = user_data.get('fitness_level', 1)
        if level <= 2:
            return 'beginner'
        elif level <= 4:
            return 'intermediate'
        else:
            return 'advanced'
    
    def _create_weight_loss_plan(self, fitness_level: str, sessions: int, time: int, equipment: List, injuries: List) -> Dict:
        """Create weight loss focused workout plan"""
        plan = {}
        
        # High cardio emphasis with strength training
        cardio_sessions = max(2, sessions - 2)
        strength_sessions = sessions - cardio_sessions
        
        session_count = 1
        
        # Add cardio sessions
        for i in range(cardio_sessions):
            day_name = f"Day {session_count}"
            cardio_exercises = self.workout_database['cardio'][fitness_level]
            
            plan[day_name] = {
                'focus': 'Cardio + Fat Burn',
                'duration': f"{time} minutes",
                'warm_up': self.workout_database['flexibility']['all_levels'][0],
                'main_workout': self._select_appropriate_exercises(cardio_exercises, equipment, injuries, time-20),
                'cool_down': self.workout_database['flexibility']['all_levels'][1]
            }
            session_count += 1
        
        # Add strength sessions
        for i in range(strength_sessions):
            day_name = f"Day {session_count}"
            strength_exercises = []
            
            # Alternate between upper and lower body
            if i % 2 == 0:
                strength_exercises.extend(self.workout_database['strength_training'][fitness_level]['upper_body'])
                strength_exercises.extend(self.workout_database['strength_training'][fitness_level]['core'])
                focus = 'Upper Body + Core'
            else:
                strength_exercises.extend(self.workout_database['strength_training'][fitness_level]['lower_body'])
                strength_exercises.extend(self.workout_database['strength_training'][fitness_level]['core'])
                focus = 'Lower Body + Core'
            
            plan[day_name] = {
                'focus': focus,
                'duration': f"{time} minutes",
                'warm_up': self.workout_database['flexibility']['all_levels'][0],
                'main_workout': self._select_appropriate_exercises(strength_exercises, equipment, injuries, time-20),
                'cool_down': self.workout_database['flexibility']['all_levels'][1]
            }
            session_count += 1
        
        return plan

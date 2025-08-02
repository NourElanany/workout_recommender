#!/usr/bin/env python3
"""
Workout Plan Recommender System Demo
Demonstrates the AI-powered personalized fitness recommendation engine
"""

from complete_recommender import CompleteWorkoutRecommender
import json

def main():
    print("🏋️ WORKOUT PLAN RECOMMENDER SYSTEM")
    print("=" * 50)
    print("Initializing AI model...")
    
    # Initialize recommender
    recommender = CompleteWorkoutRecommender()
    
    # Sample user profiles for demonstration
    sample_users = [
        {
            'name': 'Sarah - Weight Loss Beginner',
            'profile': {
                'age': 28,
                'gender': 'female',
                'fitness_level': 2,
                'experience_years': 0,
                'goals': ['weight_loss', 'general_fitness'],
                'primary_goal': 'weight_loss',
                'available_time_per_session': 45,
                'sessions_per_week': 4,
                'available_equipment': ['bodyweight', 'dumbbells'],
                'injuries': [],
                'preferred_workout_types': ['cardio', 'strength_training']
            }
        },
        {
            'name': 'Mike - Muscle Building Intermediate',
            'profile': {
                'age': 32,
                'gender': 'male',
                'fitness_level': 4,
                'experience_years': 3,
                'goals': ['muscle_gain', 'strength'],
                'primary_goal': 'muscle_gain',
                'available_time_per_session': 75,
                'sessions_per_week': 5,
                'available_equipment': ['gym_access', 'barbell', 'dumbbells'],
                'injuries': [],
                'preferred_workout_types': ['strength_training']
            }
        },
        {
            'name': 'Lisa - Endurance with Knee Injury',
            'profile': {
                'age': 45,
                'gender': 'female',
                'fitness_level': 3,
                'experience_years': 2,
                'goals': ['endurance', 'general_fitness'],
                'primary_goal': 'endurance',
                'available_time_per_session': 60,
                'sessions_per_week': 4,
                'available_equipment': ['bodyweight', 'home_equipment'],
                'injuries': ['knee_injury'],
                'preferred_workout_types': ['cardio', 'flexibility']
            }
        },
        {
            'name': 'David - Advanced Strength Training',
            'profile': {
                'age': 26,
                'gender': 'male',
                'fitness_level': 5,
                'experience_years': 6,
                'goals': ['strength', 'muscle_gain'],
                'primary_goal': 'strength',
                'available_time_per_session': 90,
                'sessions_per_week': 6,
                'available_equipment': ['gym_access', 'barbell', 'dumbbells'],
                'injuries': [],
                'preferred_workout_types': ['strength_training']
            }
        }
    ]
    
    # Generate recommendations for each user
    print("\n🤖 Generating personalized recommendations...\n")
    
    for i, user in enumerate(sample_users, 1):
        print(f"{'='*60}")
        print(f"SAMPLE USER {i}: {user['name']}")
        print(f"{'='*60}")
        
        # Get recommendation
        recommendation = recommender.recommend_workout_plan(user['profile'])
        
        # Display formatted recommendation
        formatted_output = recommender.format_recommendation(recommendation)
        print(formatted_output)
        
        print("\n" + "="*60 + "\n")
    
    # Demonstrate model logic explanation
    print("\n🧠 MODEL LOGIC EXPLANATION")
    print("=" * 50)
    print("""
The AI Recommender uses the following approach:

1. FEATURE ENGINEERING:
   • User demographics (age, gender)
   • Fitness metrics (level, experience)
   • Goal preferences (one-hot encoded)
   • Time constraints (sessions/week, duration)
   • Equipment availability
   • Injury considerations
   • Workout preferences

2. MACHINE LEARNING MODEL:
   • Random Forest Classifier (100 trees)
   • Predicts primary workout focus category
   • Features are standardized using StandardScaler
   • Model confidence indicates prediction certainty

3. PERSONALIZATION LOGIC:
   • Equipment filtering based on availability
   • Injury-safe exercise selection
   • Progressive difficulty based on fitness level
   • Time-appropriate workout structure
   • Goal-specific exercise emphasis

4. RECOMMENDATION ENGINE:
   • Combines ML prediction with rule-based logic
   • Generates weekly workout schedules
   • Provides personalized tips and guidance
   • Adapts to user constraints and preferences

5. SAFETY CONSIDERATIONS:
   • Injury modification database
   • Progressive overload principles
   • Appropriate rest periods
   • Beginner-friendly alternatives
    """)
    
    # Show feature importance if possible
    if recommender.is_trained:
        print("\n📊 MODEL INSIGHTS:")
        feature_names = [
            'age', 'gender', 'fitness_level', 'experience_years',
            'goal_weight_loss', 'goal_muscle_gain', 'goal_endurance', 
            'goal_strength', 'goal_general_fitness',
            'time_per_session', 'sessions_per_week',
            'equipment_bodyweight', 'equipment_dumbbells', 'equipment_barbell',
            'equipment_gym_access', 'equipment_home',
            'injury_knee', 'injury_back', 'injury_shoulder'
        ]
        
        importances = recommender.model.feature_importances_
        top_features = sorted(zip(feature_names, importances), 
                            key=lambda x: x[1], reverse=True)[:5]
        
        print("   Top 5 Most Important Features:")
        for feature, importance in top_features:
            print(f"   • {feature}: {importance:.3f}")
    
    print("\n✅ Demo completed successfully!")
    print("\nTo use this system:")
    print("1. Create a user profile dictionary with required attributes")
    print("2. Call recommender.recommend_workout_plan(user_profile)")
    print("3. Use recommender.format_recommendation() for readable output")

if __name__ == "__main__":
    main()

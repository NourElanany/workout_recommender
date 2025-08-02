# 🏋️ AI-Powered Workout Plan Recommender System

An intelligent fitness recommendation engine that generates personalized workout plans using machine learning and user attributes.

## 🎯 Features

- **Personalized Recommendations**: Uses ML to predict optimal workout focus based on user goals, fitness level, and constraints
- **Comprehensive Exercise Database**: 100+ exercises across strength training, cardio, and flexibility
- **Injury-Safe Planning**: Automatically modifies workouts based on user injuries and limitations  
- **Equipment Adaptation**: Tailors workouts to available equipment (bodyweight, dumbbells, gym access, etc.)
- **Progressive Difficulty**: Adjusts exercise complexity based on fitness level and experience
- **Goal-Specific Training**: Optimizes for weight loss, muscle gain, endurance, strength, or general fitness

## 🧠 Model Logic

### Machine Learning Approach
1. **Feature Engineering**: Converts user attributes into numerical features
   - Demographics (age, gender)
   - Fitness metrics (level, experience years)
   - Goals (one-hot encoded)
   - Time constraints and equipment availability
   - Injury considerations

2. **Random Forest Classifier**: Predicts primary workout focus category
   - 100 decision trees for robust predictions
   - Standardized features using StandardScaler
   - Confidence scores for prediction reliability

3. **Personalization Engine**: Combines ML predictions with rule-based logic
   - Equipment filtering and injury modifications
   - Time-appropriate workout structuring
   - Progressive overload principles

### Recommendation Categories
- **Weight Loss**: High cardio emphasis with strength training
- **Muscle Gain**: Strength training focus with progressive overload
- **Endurance**: Cardiovascular training with interval work
- **Strength**: Heavy compound movements and power training
- **General Fitness**: Balanced approach across all domains

## 🚀 Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Basic Usage
```python
from complete_recommender import CompleteWorkoutRecommender

# Initialize recommender
recommender = CompleteWorkoutRecommender()

# Define user profile
user_profile = {
    'age': 28,
    'gender': 'female',
    'fitness_level': 3,  # 1-5 scale
    'experience_years': 2,
    'goals': ['weight_loss', 'general_fitness'],
    'primary_goal': 'weight_loss',
    'available_time_per_session': 45,  # minutes
    'sessions_per_week': 4,
    'available_equipment': ['bodyweight', 'dumbbells'],
    'injuries': [],  # e.g., ['knee_injury', 'back_injury']
    'preferred_workout_types': ['cardio', 'strength_training']
}

# Get recommendation
recommendation = recommender.recommend_workout_plan(user_profile)

# Display formatted output
print(recommender.format_recommendation(recommendation))
```

### Run Demo
```bash
python demo_recommender.py
```

## 📊 Sample Output

```
🏋️ PERSONALIZED WORKOUT PLAN RECOMMENDATION
==================================================

👤 USER PROFILE:
   • Age: 28
   • Gender: Female
   • Fitness Level: 3/5
   • Experience: 2 years
   • Goals: weight_loss, general_fitness
   • Sessions/Week: 4
   • Time/Session: 45 minutes
   • Equipment: bodyweight, dumbbells
   • Injuries: None

🎯 AI PREDICTION:
   • Primary Focus: Weight Loss
   • Confidence: 87.3%

📅 WEEKLY WORKOUT PLAN:

   Day 1: Cardio + Fat Burn (45 minutes)
      1. HIIT Circuit - 20-25 min
      2. Jogging - 25-35 min
      3. Rowing - 20-30 min

   Day 2: Upper Body + Core (45 minutes)
      1. Push-ups - 3 sets × 8-12
      2. Dumbbell Chest Press - 3 sets × 10-12
      3. Seated Row - 3 sets × 10-12
      4. Plank - 3 sets × 30-45 sec

💡 PERSONALIZED RECOMMENDATIONS:
   • 🔥 Focus on maintaining a caloric deficit
   • ⚡ Include HIIT for maximum calorie burn
   • 📊 Track progress with measurements, not just weight
   • 💧 Stay hydrated throughout your workouts
```

## 🏗️ System Architecture

### Core Components

1. **`complete_recommender.py`**: Main recommender class with ML model
2. **`demo_recommender.py`**: Demonstration script with sample users
3. **Exercise Database**: Comprehensive workout library organized by:
   - Training type (strength, cardio, flexibility)
   - Difficulty level (beginner, intermediate, advanced)
   - Body part focus (upper, lower, core)
   - Equipment requirements

### Key Classes & Methods

- `CompleteWorkoutRecommender`: Main recommender system
  - `recommend_workout_plan()`: Generate personalized recommendations
  - `train_model()`: Train the ML model on user profiles
  - `format_recommendation()`: Create readable output

## 🔧 Customization

### Adding New Exercises
Extend the `workout_database` in `_initialize_workout_database()`:

```python
'new_exercise_category': {
    'beginner': [
        {
            'name': 'Exercise Name',
            'sets': 3,
            'reps': '10-12',
            'rest': 60,
            'equipment': 'required_equipment'
        }
    ]
}
```

### Injury Modifications
Add new injury types in the `injury_modifications` section:

```python
'new_injury_type': {
    'avoid': ['exercise1', 'exercise2'],
    'alternatives': ['safe_exercise1', 'safe_exercise2']
}
```

## 📈 Model Performance

The system uses synthetic training data to demonstrate ML capabilities. In production:
- Train on real user data and workout outcomes
- Implement feedback loops for continuous improvement
- A/B test different recommendation strategies
- Track user engagement and goal achievement

## 🛡️ Safety Features

- **Injury Prevention**: Automatic exercise filtering based on user injuries
- **Progressive Overload**: Gradual difficulty increases based on experience
- **Equipment Safety**: Only recommends exercises for available equipment
- **Time Management**: Respects user time constraints
- **Recovery Consideration**: Appropriate rest periods and workout distribution

## 🔮 Future Enhancements

- **Nutrition Integration**: Meal planning based on fitness goals
- **Progress Tracking**: Workout logging and performance analytics
- **Social Features**: Community challenges and workout sharing
- **Wearable Integration**: Heart rate and activity data incorporation
- **Video Demonstrations**: Exercise form and technique guidance

## 📝 License

This project is for educational and demonstration purposes. Feel free to adapt and extend for your specific use case.

---

**Built with ❤️ for the fitness community**
"# workout_recommender" 

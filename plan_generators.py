from typing import Dict, List

class PlanGenerators:
    """Plan generation methods for different fitness goals"""
    
    def _create_muscle_gain_plan(self, fitness_level: str, sessions: int, time: int, equipment: List, injuries: List) -> Dict:
        """Create muscle gain focused workout plan"""
        plan = {}
        
        # Strength training emphasis
        strength_sessions = max(3, sessions)
        
        body_parts = ['upper_body', 'lower_body', 'upper_body', 'lower_body', 'upper_body', 'lower_body']
        
        for i in range(min(strength_sessions, 6)):
            day_name = f"Day {i+1}"
            body_part = body_parts[i % len(body_parts)]
            
            strength_exercises = self.workout_database['strength_training'][fitness_level][body_part]
            if body_part == 'upper_body':
                strength_exercises.extend(self.workout_database['strength_training'][fitness_level]['core'][:2])
            
            plan[day_name] = {
                'focus': f"{body_part.replace('_', ' ').title()} Strength",
                'duration': f"{time} minutes",
                'warm_up': self.workout_database['flexibility']['all_levels'][0],
                'main_workout': self._select_appropriate_exercises(strength_exercises, equipment, injuries, time-20),
                'cool_down': self.workout_database['flexibility']['all_levels'][1]
            }
        
        return plan
    
    def _create_endurance_plan(self, fitness_level: str, sessions: int, time: int, equipment: List, injuries: List) -> Dict:
        """Create endurance focused workout plan"""
        plan = {}
        
        # High cardio with some strength
        cardio_sessions = max(3, sessions - 1)
        
        for i in range(sessions):
            day_name = f"Day {i+1}"
            
            if i < cardio_sessions:
                cardio_exercises = self.workout_database['cardio'][fitness_level]
                plan[day_name] = {
                    'focus': 'Cardiovascular Endurance',
                    'duration': f"{time} minutes",
                    'warm_up': self.workout_database['flexibility']['all_levels'][0],
                    'main_workout': self._select_appropriate_exercises(cardio_exercises, equipment, injuries, time-20),
                    'cool_down': self.workout_database['flexibility']['all_levels'][1]
                }
            else:
                # Light strength training
                strength_exercises = self.workout_database['strength_training'][fitness_level]['core']
                plan[day_name] = {
                    'focus': 'Core Strength + Recovery',
                    'duration': f"{time} minutes",
                    'warm_up': self.workout_database['flexibility']['all_levels'][0],
                    'main_workout': self._select_appropriate_exercises(strength_exercises, equipment, injuries, time-20),
                    'cool_down': self.workout_database['flexibility']['all_levels'][3]  # Foam rolling
                }
        
        return plan
    
    def _create_strength_plan(self, fitness_level: str, sessions: int, time: int, equipment: List, injuries: List) -> Dict:
        """Create strength focused workout plan"""
        plan = {}
        
        # Heavy strength training focus
        body_parts = ['upper_body', 'lower_body', 'upper_body', 'lower_body']
        
        for i in range(sessions):
            day_name = f"Day {i+1}"
            body_part = body_parts[i % len(body_parts)]
            
            strength_exercises = self.workout_database['strength_training'][fitness_level][body_part]
            
            plan[day_name] = {
                'focus': f"{body_part.replace('_', ' ').title()} Strength",
                'duration': f"{time} minutes",
                'warm_up': self.workout_database['flexibility']['all_levels'][0],
                'main_workout': self._select_appropriate_exercises(strength_exercises, equipment, injuries, time-15),
                'cool_down': self.workout_database['flexibility']['all_levels'][1]
            }
        
        return plan
    
    def _create_general_fitness_plan(self, fitness_level: str, sessions: int, time: int, equipment: List, injuries: List) -> Dict:
        """Create general fitness workout plan"""
        plan = {}
        
        # Balanced approach
        workout_types = ['cardio', 'upper_strength', 'lower_strength', 'flexibility']
        
        for i in range(sessions):
            day_name = f"Day {i+1}"
            workout_type = workout_types[i % len(workout_types)]
            
            if workout_type == 'cardio':
                exercises = self.workout_database['cardio'][fitness_level]
                focus = 'Cardiovascular Health'
            elif workout_type == 'upper_strength':
                exercises = self.workout_database['strength_training'][fitness_level]['upper_body']
                focus = 'Upper Body Strength'
            elif workout_type == 'lower_strength':
                exercises = self.workout_database['strength_training'][fitness_level]['lower_body']
                focus = 'Lower Body Strength'
            else:  # flexibility
                exercises = self.workout_database['flexibility']['all_levels']
                focus = 'Flexibility & Mobility'
            
            plan[day_name] = {
                'focus': focus,
                'duration': f"{time} minutes",
                'warm_up': self.workout_database['flexibility']['all_levels'][0],
                'main_workout': self._select_appropriate_exercises(exercises, equipment, injuries, time-20),
                'cool_down': self.workout_database['flexibility']['all_levels'][1]
            }
        
        return plan
    
    def _select_appropriate_exercises(self, exercises: List, equipment: List, injuries: List, target_time: int) -> List:
        """Select exercises based on available equipment and injury considerations"""
        filtered_exercises = []
        
        for exercise in exercises:
            # Check equipment compatibility
            exercise_equipment = exercise.get('equipment', 'bodyweight')
            if exercise_equipment in equipment or exercise_equipment == 'bodyweight':
                
                # Check injury compatibility
                exercise_name_lower = exercise['name'].lower()
                is_safe = True
                
                for injury in injuries:
                    if injury in self.workout_database['injury_modifications']:
                        avoid_exercises = self.workout_database['injury_modifications'][injury]['avoid']
                        for avoid in avoid_exercises:
                            if avoid.lower() in exercise_name_lower:
                                is_safe = False
                                break
                
                if is_safe:
                    filtered_exercises.append(exercise)
        
        # Limit exercises based on available time
        max_exercises = max(3, target_time // 10)  # Rough estimate
        return filtered_exercises[:max_exercises]
    
    def _generate_recommendations(self, user_data: Dict, focus: str) -> List[str]:
        """Generate personalized recommendations and tips"""
        recommendations = []
        
        # General recommendations based on focus
        if focus == 'weight_loss':
            recommendations.extend([
                "Focus on maintaining a caloric deficit through diet and exercise",
                "Incorporate high-intensity interval training (HIIT) for maximum calorie burn",
                "Stay consistent with your cardio sessions",
                "Track your progress with measurements, not just weight"
            ])
        elif focus == 'muscle_gain':
            recommendations.extend([
                "Ensure adequate protein intake (0.8-1g per lb of body weight)",
                "Progressive overload is key - gradually increase weights",
                "Get 7-9 hours of quality sleep for muscle recovery",
                "Consider creatine supplementation for strength gains"
            ])
        elif focus == 'endurance':
            recommendations.extend([
                "Build your aerobic base with longer, moderate-intensity sessions",
                "Include interval training to improve VO2 max",
                "Stay properly hydrated before, during, and after workouts",
                "Gradually increase training volume by 10% per week"
            ])
        elif focus == 'strength':
            recommendations.extend([
                "Focus on compound movements for maximum strength gains",
                "Allow adequate rest between sets (2-3 minutes for heavy lifts)",
                "Track your lifts and aim for progressive overload",
                "Consider working with a qualified trainer for proper form"
            ])
        
        # Injury-specific recommendations
        injuries = user_data.get('injuries', [])
        for injury in injuries:
            if injury == 'knee_injury':
                recommendations.append("Focus on low-impact exercises and strengthen surrounding muscles")
            elif injury == 'back_injury':
                recommendations.append("Prioritize core strengthening and avoid heavy spinal loading")
            elif injury == 'shoulder_injury':
                recommendations.append("Work on shoulder mobility and avoid overhead movements initially")
        
        # Equipment-based recommendations
        equipment = user_data.get('available_equipment', [])
        if 'bodyweight' in equipment and len(equipment) == 1:
            recommendations.append("Bodyweight exercises can be highly effective - focus on progression and form")
        elif 'gym_access' in equipment:
            recommendations.append("Take advantage of gym equipment variety for comprehensive training")
        
        return recommendations

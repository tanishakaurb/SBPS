"""
Personalized recommendations engine.
Generates context-aware wellness tips based on student's data.
"""


def get_recommendations(features: dict, burnout_score: float, label: str) -> dict:
    """Return dict of category → list of {tip, priority} dicts."""
    recs = {}

    # ── Sleep ────────────────────────────────────────────────────────────────
    sleep = features["sleep_hours"]
    sleep_tips = []
    if sleep < 6:
        sleep_tips += [
            {"tip": "You're severely sleep-deprived! Aim for 7–9 hours — sleep directly impacts memory consolidation and mental health.", "priority": "High"},
            {"tip": "Set a strict 'device-off' time 45 minutes before bed. Blue light blocks melatonin production.", "priority": "High"},
            {"tip": "Try the 4-7-8 breathing technique: inhale 4s, hold 7s, exhale 8s. Falls asleep 3× faster.", "priority": "Medium"},
        ]
    elif sleep < 7:
        sleep_tips += [
            {"tip": "You're slightly under the recommended 7–9 hours. Try shifting bedtime 30 minutes earlier this week.", "priority": "Medium"},
            {"tip": "Consistent wake-up times (even weekends) regulate your circadian rhythm and improve sleep quality.", "priority": "Low"},
        ]
    else:
        sleep_tips += [
            {"tip": "Great sleep schedule! Maintain consistency — irregular sleep even at 8h can reduce cognitive performance.", "priority": "Low"},
        ]
    recs["Sleep"] = sleep_tips

    # ── Study ────────────────────────────────────────────────────────────────
    study = features["study_hours"]
    anxiety = features["exam_anxiety"]
    study_tips = []
    if study > 10:
        study_tips += [
            {"tip": "Studying 10+ hours daily leads to diminishing returns. Break it into 4×90-minute focused Pomodoro blocks with 20-min breaks.", "priority": "High"},
            {"tip": "Use active recall (flashcards, self-quizzing) instead of passive re-reading — proven to retain 2× more information.", "priority": "High"},
        ]
    elif study > 6:
        study_tips += [
            {"tip": "Your study load is moderate. Try the Feynman Technique — explain each concept to yourself simply to identify gaps.", "priority": "Medium"},
        ]
    if anxiety > 7:
        study_tips += [
            {"tip": "High exam anxiety detected. Practice past papers under timed conditions to normalize test-taking stress.", "priority": "High"},
            {"tip": "Reframe anxiety as excitement. Both have the same physiology — telling yourself 'I'm excited' improves test performance by 17%.", "priority": "Medium"},
        ]
    if not study_tips:
        study_tips = [{"tip": "Your study-life balance looks healthy. Keep using structured study sessions and regular review cycles.", "priority": "Low"}]
    recs["Study"] = study_tips

    # ── Exercise ─────────────────────────────────────────────────────────────
    exercise = features["exercise_days"]
    exercise_tips = []
    if exercise < 2:
        exercise_tips += [
            {"tip": "You're exercising very little. Even 20 minutes of walking 3×/week reduces cortisol (stress hormone) by 26%.", "priority": "High"},
            {"tip": "Start micro-workouts: 10 jumping jacks + 10 push-ups between study sessions. No gym required.", "priority": "Medium"},
        ]
    elif exercise < 4:
        exercise_tips += [
            {"tip": "Try adding one more exercise day. Yoga or stretching counts — it reduces exam anxiety and improves focus.", "priority": "Medium"},
        ]
    else:
        exercise_tips += [
            {"tip": "Excellent exercise routine! Physical activity is one of the strongest predictors of burnout resilience.", "priority": "Low"},
        ]
    recs["Exercise"] = exercise_tips

    # ── Social ───────────────────────────────────────────────────────────────
    social = features["social_hours"]
    support = features["support_system"]
    social_tips = []
    if social < 5:
        social_tips += [
            {"tip": "Very low social interaction is a burnout amplifier. Schedule at least one social activity per week — even a 30-min coffee chat helps.", "priority": "High"},
        ]
    if support < 5:
        social_tips += [
            {"tip": "Your support system needs strengthening. Reach out to one trusted friend, family member, or counselor this week.", "priority": "High"},
            {"tip": "Consider joining a study group or campus club. Peer support reduces academic stress significantly.", "priority": "Medium"},
        ]
    if not social_tips:
        social_tips = [{"tip": "Good social balance! Maintaining these connections will buffer you against academic stress spikes.", "priority": "Low"}]
    recs["Social"] = social_tips

    # ── Stress ───────────────────────────────────────────────────────────────
    stress = features["stress_level"]
    motivation = features["motivation"]
    stress_tips = []
    if stress > 7:
        stress_tips += [
            {"tip": "Critical stress level! Practice 10 minutes of mindfulness meditation daily — proven to reduce cortisol and improve GPA.", "priority": "High"},
            {"tip": "Write a 'worry list' before studying. Externalizing anxieties clears mental RAM and improves focus by 29%.", "priority": "High"},
            {"tip": "Consider speaking to a campus counselor. Mental health support is a strength, not a weakness.", "priority": "High"},
        ]
    elif stress > 5:
        stress_tips += [
            {"tip": "Moderate stress. Try box breathing (4s inhale, 4s hold, 4s exhale, 4s hold) before stressful tasks.", "priority": "Medium"},
        ]
    if motivation < 4:
        stress_tips += [
            {"tip": "Low motivation often signals burnout onset. Break your goals into tiny wins — celebrate each completed task.", "priority": "High"},
            {"tip": "Reconnect with your 'why' — write down 3 reasons you chose your course. Read them every morning.", "priority": "Medium"},
        ]
    if not stress_tips:
        stress_tips = [{"tip": "Stress levels are manageable. Maintain your coping strategies and keep monitoring weekly.", "priority": "Low"}]
    recs["Stress"] = stress_tips

    # ── Screen Time ──────────────────────────────────────────────────────────
    screen = features["screen_time"]
    screen_tips = []
    if screen > 6:
        screen_tips += [
            {"tip": "High non-study screen time drains cognitive bandwidth. Use app timers (Forest, StayFocusd) to cap social media to 45 min/day.", "priority": "High"},
            {"tip": "No screens 1 hour before bed. Replace with reading, journaling, or light stretching for better sleep quality.", "priority": "Medium"},
        ]
    elif screen > 3:
        screen_tips += [
            {"tip": "Screen time is moderate. Try 'phone stacking' during meals and study sessions for micro-detox moments.", "priority": "Low"},
        ]
    else:
        screen_tips = [{"tip": "Excellent screen time management! Your digital discipline positively impacts focus and sleep.", "priority": "Low"}]
    recs["Screen"] = screen_tips

    # ── Mindset (always add for high burnout) ────────────────────────────────
    if burnout_score >= 7:
        recs["Mindset"] = [
            {"tip": "You're showing signs of significant burnout. Immediately reduce non-essential commitments for the next 2 weeks.", "priority": "High"},
            {"tip": "Practice self-compassion — burnout is not a personal failure, it's a signal from your body. Rest is productive.", "priority": "High"},
            {"tip": "Create an 'energy audit': list what drains you and what recharges you. Systematically reduce drainers.", "priority": "Medium"},
        ]
    elif burnout_score >= 4:
        recs["Mindset"] = [
            {"tip": "You're in the moderate zone — the perfect time to build protective habits before burnout escalates.", "priority": "Medium"},
            {"tip": "Start a 5-minute daily journaling habit to track energy levels and spot patterns early.", "priority": "Low"},
        ]

    return recs

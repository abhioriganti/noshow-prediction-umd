"""
Synthetic dataset generator for UMD Counseling Center No-Show Prediction project.

Simulates appointment records across Fall 2025 and Spring 2026 semesters with
realistic no-show probabilities driven by the same factors the proposal targets:
semester timing, weather, reminders, student profile, and prior no-show history.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

# ── Config ─────────────────────────────────────────────────────────────────────
N_APPOINTMENTS = 8000
N_STUDENTS      = 1500
N_COUNSELORS    = 15
OUTPUT_PATH     = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic",
                               "umd_counseling_appointments.csv")

# ── Student pool ───────────────────────────────────────────────────────────────
students = pd.DataFrame({
    "student_id": [f"STU{str(i).zfill(4)}" for i in range(1, N_STUDENTS + 1)],
    "year_of_study": np.random.choice(
        ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"],
        N_STUDENTS, p=[0.25, 0.20, 0.20, 0.20, 0.15]
    ),
    "gpa_range": np.random.choice(
        ["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", "3.5-4.0"],
        N_STUDENTS, p=[0.05, 0.10, 0.25, 0.35, 0.25]
    ),
    "mental_health_severity": np.random.choice(
        ["Mild", "Moderate", "Severe"],
        N_STUDENTS, p=[0.40, 0.40, 0.20]
    ),
    "distance_category": np.random.choice(
        ["On-Campus", "Near (<1 mile)", "Far (>1 mile)"],
        N_STUDENTS, p=[0.30, 0.45, 0.25]
    ),
    "insurance_type": np.random.choice(
        ["University Plan", "Private", "Uninsured"],
        N_STUDENTS, p=[0.50, 0.40, 0.10]
    ),
})
student_lookup = students.set_index("student_id").to_dict("index")

# ── Counselor pool ─────────────────────────────────────────────────────────────
counselors = [f"CNSL{str(i).zfill(2)}" for i in range(1, N_COUNSELORS + 1)]

# ── Academic calendar (weekdays only, Fall 2025 + Spring 2026) ─────────────────
def build_calendar():
    """Return list of (date, semester_label, week_number) for both semesters."""
    calendar = []
    semesters = [
        ("Fall 2025",   datetime(2025, 8, 25),  datetime(2025, 12, 12)),
        ("Spring 2026", datetime(2026, 1, 26),  datetime(2026, 5, 15)),
    ]
    for label, start, end in semesters:
        week = 1
        current = start
        while current <= end:
            if current.weekday() < 5:          # Mon–Fri only
                calendar.append((current, label, week))
            if current.weekday() == 4:         # end of work-week → advance week
                week += 1
            current += timedelta(days=1)
    return calendar

calendar = build_calendar()

# ── Appointment metadata options ───────────────────────────────────────────────
APPT_TYPES  = ["Initial Intake", "Follow-up", "Crisis", "Group Session"]
APPT_PROBS  = [0.20, 0.55, 0.05, 0.20]
TIME_SLOTS  = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM", "12:00 PM",
               "1:00 PM",  "2:00 PM",  "3:00 PM",  "4:00 PM",  "5:00 PM"]
LEAD_DAYS   = [1, 2, 3, 7, 14, 21, 30]
LEAD_PROBS  = [0.05, 0.10, 0.15, 0.30, 0.25, 0.10, 0.05]

def pick_weather(semester, week):
    """Seasonal weather distribution."""
    if (semester == "Fall 2025" and week >= 12) or \
       (semester == "Spring 2026" and week <= 4):
        return np.random.choice(["Clear","Cloudy","Rain","Snow"], p=[0.25,0.30,0.25,0.20])
    return np.random.choice(["Clear","Cloudy","Rain","Snow"], p=[0.50,0.30,0.15,0.05])

def no_show_probability(row_data, student_info, hist_rate):
    """Compute no-show probability from appointment and student features."""
    p = 0.12   # base rate — calibrated to yield ~20-25% overall

    # Semester / academic pressure
    if row_data["is_exam_week"]:
        p += 0.10
    if row_data["semester_week"] in [1, 2]:    # start of semester jitters
        p += 0.03

    # Scheduling factors
    if row_data["day_of_week"] in ["Monday", "Friday"]:
        p += 0.03
    if row_data["appointment_time"] in ["8:00 AM", "5:00 PM"]:
        p += 0.03
    if row_data["days_until_appointment"] <= 2:
        p -= 0.03   # short lead → still fresh in memory

    # Reminder
    if not row_data["reminder_sent"]:
        p += 0.07

    # Appointment type
    if row_data["appointment_type"] == "Initial Intake":
        p += 0.04   # first-timers more likely to bail
    elif row_data["appointment_type"] == "Crisis":
        p -= 0.08   # crisis appointments almost always attended

    # Weather
    if row_data["weather"] in ["Rain", "Snow"]:
        p += 0.05

    # Student profile
    if student_info["year_of_study"] == "Freshman":
        p += 0.04
    if student_info["gpa_range"] == "<2.0":
        p += 0.04
    if student_info["mental_health_severity"] == "Severe":
        p -= 0.03   # more motivated to attend
    if student_info["distance_category"] == "Far (>1 mile)":
        p += 0.03
    if student_info["insurance_type"] == "Uninsured":
        p += 0.02

    # Prior no-show history
    if hist_rate > 0.50:
        p += 0.12
    elif hist_rate > 0.30:
        p += 0.07
    elif hist_rate == 0.0 and row_data["prior_appointments"] > 2:
        p -= 0.04   # reliable attendee

    return float(np.clip(p, 0.02, 0.95))

# ── Generate records ───────────────────────────────────────────────────────────
student_history = {sid: {"total": 0, "no_shows": 0} for sid in students["student_id"]}
records = []

for i in range(N_APPOINTMENTS):
    appt_date, semester, sem_week = random.choice(calendar)
    student_id = random.choice(students["student_id"].tolist())
    s_info     = student_lookup[student_id]
    hist       = student_history[student_id]
    hist_rate  = hist["no_shows"] / hist["total"] if hist["total"] > 0 else 0.0

    lead_days    = np.random.choice(LEAD_DAYS, p=LEAD_PROBS)
    scheduled_dt = appt_date - timedelta(days=int(lead_days))
    time_slot    = random.choice(TIME_SLOTS)
    appt_type    = np.random.choice(APPT_TYPES, p=APPT_PROBS)
    counselor    = random.choice(counselors)
    reminder     = int(np.random.random() < 0.75)
    remind_days  = int(np.random.choice([1, 2, 3])) if reminder else 0
    weather      = pick_weather(semester, sem_week)
    is_exam      = int(sem_week in [7, 8, 15, 16])

    row_data = {
        "day_of_week":           appt_date.strftime("%A"),
        "appointment_time":      time_slot,
        "days_until_appointment": lead_days,
        "reminder_sent":         reminder,
        "appointment_type":      appt_type,
        "weather":               weather,
        "is_exam_week":          is_exam,
        "semester_week":         sem_week,
        "prior_appointments":    hist["total"],
    }

    p_noshow = no_show_probability(row_data, s_info, hist_rate)
    no_show  = int(np.random.random() < p_noshow)

    student_history[student_id]["total"]    += 1
    student_history[student_id]["no_shows"] += no_show

    records.append({
        "appointment_id":          f"APPT{str(i + 1).zfill(5)}",
        "student_id":              student_id,
        "counselor_id":            counselor,
        "scheduled_date":          scheduled_dt.date(),
        "appointment_date":        appt_date.date(),
        "appointment_time":        time_slot,
        "day_of_week":             appt_date.strftime("%A"),
        "semester":                semester,
        "semester_week":           sem_week,
        "is_exam_week":            is_exam,
        "days_until_appointment":  lead_days,
        "appointment_type":        appt_type,
        "counselor_id_assigned":   counselor,
        "reminder_sent":           reminder,
        "reminder_days_before":    remind_days,
        "weather":                 weather,
        "year_of_study":           s_info["year_of_study"],
        "gpa_range":               s_info["gpa_range"],
        "mental_health_severity":  s_info["mental_health_severity"],
        "distance_category":       s_info["distance_category"],
        "insurance_type":          s_info["insurance_type"],
        "prior_appointments":      hist["total"] - 1,   # before this one
        "prior_no_shows":          hist["no_shows"] - no_show,
        "historical_noshow_rate":  round((hist["no_shows"] - no_show) /
                                         max(hist["total"] - 1, 1), 3),
        "no_show":                 no_show,
    })

df = pd.DataFrame(records)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# ── Summary ────────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  UMD Counseling Center — Synthetic Dataset Summary")
print(f"{'='*55}")
print(f"  Total appointments : {len(df):,}")
print(f"  Unique students    : {df['student_id'].nunique():,}")
print(f"  Unique counselors  : {df['counselor_id'].nunique():,}")
print(f"  Date range         : {df['appointment_date'].min()} to {df['appointment_date'].max()}")
print(f"  Overall no-show    : {df['no_show'].mean():.1%}")
print(f"\n  No-show by appointment type:")
print(df.groupby("appointment_type")["no_show"].mean().apply(lambda x: f"    {x:.1%}").to_string())
print(f"\n  No-show by semester week bucket:")
df["week_bucket"] = pd.cut(df["semester_week"], bins=[0,4,8,12,16],
                            labels=["Weeks 1-4","Weeks 5-8 (Midterms)","Weeks 9-12","Weeks 13-16 (Finals)"])
print(df.groupby("week_bucket", observed=True)["no_show"].mean().apply(lambda x: f"    {x:.1%}").to_string())
print(f"\n  Saved to: {os.path.abspath(OUTPUT_PATH)}")
print(f"{'='*55}\n")

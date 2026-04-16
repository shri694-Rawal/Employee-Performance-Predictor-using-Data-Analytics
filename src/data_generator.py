import numpy as np
import pandas as pd


def generate_synthetic_employee_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Create a synthetic HR dataset for employee performance prediction."""
    np.random.seed(random_state)

    departments = [
        "Sales",
        "Marketing",
        "Finance",
        "HR",
        "IT",
        "Operations",
        "R&D",
        "Customer Support",
    ]
    education_levels = ["Bachelor", "Master", "MBA", "Diploma"]
    genders = ["Male", "Female", "Other"]
    job_levels = ["Junior", "Mid", "Senior", "Lead"]

    employee_id = [f"EMP{1000 + i}" for i in range(n_samples)]
    age = np.random.randint(22, 58, size=n_samples)
    gender = np.random.choice(genders, size=n_samples, p=[0.45, 0.45, 0.10])
    experience_years = np.clip(
        (age - 21) * np.random.uniform(0.4, 0.9, size=n_samples),
        0,
        35,
    ).round(1)
    education = np.random.choice(education_levels, size=n_samples, p=[0.50, 0.30, 0.12, 0.08])
    department = np.random.choice(departments, size=n_samples)
    job_level = np.random.choice(job_levels, size=n_samples, p=[0.28, 0.35, 0.25, 0.12])
    manager_tenure_years = np.round(np.random.exponential(scale=2, size=n_samples), 1)
    projects_count = np.random.poisson(lam=4, size=n_samples) + 1
    avg_task_delay_days = np.round(np.random.normal(loc=1.5, scale=5.0, size=n_samples), 1)
    on_time_delivery_rate = np.clip(np.random.beta(a=5, b=2, size=n_samples), 0.25, 1.0)
    bug_count = np.random.poisson(lam=4.5, size=n_samples)
    code_review_score = np.round(np.clip(np.random.normal(loc=3.9, scale=0.7, size=n_samples), 1.0, 5.0), 1)
    qa_defect_density = np.round(np.clip(np.random.normal(loc=3.0, scale=1.3, size=n_samples), 0.5, 8.0), 2)
    story_points_completed = np.clip(
        np.round(np.random.normal(loc=28, scale=8, size=n_samples)), 5, 55
    ).astype(int)
    billable_hours_ratio = np.round(np.clip(np.random.beta(a=6, b=3, size=n_samples), 0.3, 1.0), 2)
    training_hours = np.clip(
        np.round(np.random.normal(loc=28, scale=16, size=n_samples)), 0, 120
    ).astype(int)
    certifications_count = np.random.poisson(lam=1.2, size=n_samples)
    hackathon_participation = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
    sick_days = np.clip(np.round(np.random.poisson(lam=2, size=n_samples)), 0, 15).astype(int)
    unplanned_absences = np.clip(np.round(np.random.poisson(lam=1, size=n_samples)), 0, 8).astype(int)
    avg_login_hours = np.round(np.clip(np.random.normal(loc=8.2, scale=1.1, size=n_samples), 5.0, 11.5), 1)
    peer_feedback_score = np.round(np.clip(np.random.normal(loc=3.8, scale=0.8, size=n_samples), 1.0, 5.0), 1)
    manager_feedback_score = np.round(np.clip(np.random.normal(loc=3.9, scale=0.7, size=n_samples), 1.0, 5.0), 1)
    promotions_in_2y = np.random.choice([0, 1], size=n_samples, p=[0.78, 0.22])
    salary_percentile_band = np.random.choice(["Low", "Middle", "Upper Middle", "High"], size=n_samples, p=[0.18, 0.50, 0.24, 0.08])

    base_performance = (
        on_time_delivery_rate * 18
        + code_review_score * 10
        + manager_feedback_score * 12
        + peer_feedback_score * 8
        + np.clip(5 - qa_defect_density, 0, 5) * 4
        + np.clip((story_points_completed - 15) / 10, 0, 4) * 4
        + np.clip(1 - avg_task_delay_days / 20, 0, 1) * 7
        + np.clip(1 - bug_count / 15, 0, 1) * 4
        + np.clip(training_hours / 80, 0, 1) * 3
        + billable_hours_ratio * 3
    )

    team_support = np.where(manager_tenure_years > 2, 2, 0) + np.where(promotions_in_2y == 1, 1.5, 0)
    random_noise = np.random.normal(loc=0.0, scale=3.5, size=n_samples)
    performance_score = np.round(base_performance + team_support + random_noise, 1)

    perf_band_next = pd.qcut(
        performance_score,
        q=[0, 0.28, 0.75, 1.0],
        labels=["Low", "Medium", "High"],
    )

    data = pd.DataFrame(
        {
            "employee_id": employee_id,
            "age": age,
            "gender": gender,
            "education_level": education,
            "experience_years": experience_years,
            "department": department,
            "job_level": job_level,
            "manager_tenure_years": manager_tenure_years,
            "projects_count": projects_count,
            "avg_task_delay_days": avg_task_delay_days,
            "on_time_delivery_rate": np.round(on_time_delivery_rate, 2),
            "bug_count": bug_count,
            "code_review_score": code_review_score,
            "qa_defect_density": qa_defect_density,
            "story_points_completed": story_points_completed,
            "billable_hours_ratio": billable_hours_ratio,
            "training_hours": training_hours,
            "certifications_count": certifications_count,
            "hackathon_participation": hackathon_participation,
            "sick_days": sick_days,
            "unplanned_absences": unplanned_absences,
            "avg_login_hours": avg_login_hours,
            "peer_feedback_score": peer_feedback_score,
            "manager_feedback_score": manager_feedback_score,
            "promotions_in_2y": promotions_in_2y,
            "salary_percentile_band": salary_percentile_band,
            "performance_score": performance_score,
            "perf_band_next": perf_band_next.astype(str),
        }
    )

    data["performance_score"] = data["performance_score"].clip(lower=0.0, upper=100.0)
    return data


if __name__ == "__main__":
    df = generate_synthetic_employee_data(n_samples=1200)
    df.to_csv("../data/employee_data.csv", index=False)
    print("Synthetic employee dataset created at data/employee_data.csv")

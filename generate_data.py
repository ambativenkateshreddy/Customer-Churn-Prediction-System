import numpy as np
import pandas as pd
import os

# Set seed for reproducibility
np.random.seed(42)

# Number of records
n_records = 10000

print(f"Generating synthetic churn dataset of {n_records} records...")

# Generate IDs and basic demographics
customer_ids = np.arange(15600000, 15600000 + n_records)

surnames = [
    "Smith", "Johnston", "Wood", "White", "Green", "Brown", "Taylor", "Miller", 
    "Davis", "Garcia", "Rodriguez", "Wilson", "Martinez", "Anderson", "Taylor", 
    "Thomas", "Hernandez", "Moore", "Martin", "Jackson", "Thompson", "White", 
    "Lopez", "Lee", "Gonzalez", "Harris", "Clark", "Lewis", "Robinson", "Walker"
]
customer_surnames = np.random.choice(surnames, size=n_records)

# Demographic features
credit_scores = np.random.normal(loc=650, scale=90, size=n_records).astype(int)
credit_scores = np.clip(credit_scores, 350, 850)

geographies = np.random.choice(["France", "Spain", "Germany"], size=n_records, p=[0.5, 0.25, 0.25])
genders = np.random.choice(["Male", "Female"], size=n_records, p=[0.54, 0.46])

# Age distribution: mostly adults, some seniors
ages = np.random.exponential(scale=15, size=n_records) + 22
ages = np.clip(ages, 18, 92).astype(int)

# Account details
tenures = np.random.randint(0, 11, size=n_records)
balances = np.zeros(n_records)
# French and Spanish customers have 30% rate of 0 balance; German customers always have a balance
for i in range(n_records):
    if geographies[i] == "Germany":
        balances[i] = np.random.normal(loc=120000, scale=30000)
    else:
        if np.random.rand() > 0.3:
            balances[i] = np.random.normal(loc=100000, scale=40000)
balances = np.clip(balances, 0, 250000)

num_of_products = np.random.choice([1, 2, 3, 4], size=n_records, p=[0.50, 0.45, 0.04, 0.01])
has_cr_card = np.random.choice([0, 1], size=n_records, p=[0.3, 0.7])
is_active_member = np.random.choice([0, 1], size=n_records, p=[0.48, 0.52])
estimated_salaries = np.random.uniform(10000, 200000, size=n_records)

# SaaS/Telecom oriented features
contracts = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_records, p=[0.55, 0.20, 0.25])
paperless_billings = np.random.choice(["Yes", "No"], size=n_records, p=[0.60, 0.40])
payment_methods = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    size=n_records,
    p=[0.35, 0.25, 0.20, 0.20]
)
tech_supports = np.random.choice(["Yes", "No"], size=n_records, p=[0.35, 0.65])
monthly_charges = np.random.uniform(20.0, 120.0, size=n_records)

# Total charges calculated based on tenure and monthly charges, plus some noise
total_charges = np.zeros(n_records)
for i in range(n_records):
    months = max(1, tenures[i] * 12)
    # add some noise
    noise = np.random.normal(loc=0, scale=monthly_charges[i] * 2)
    total_charges[i] = max(monthly_charges[i], monthly_charges[i] * months + noise)

# Create DataFrame
df = pd.DataFrame({
    "CustomerId": customer_ids,
    "Surname": customer_surnames,
    "CreditScore": credit_scores,
    "Geography": geographies,
    "Gender": genders,
    "Age": ages,
    "Tenure": tenures,
    "Balance": balances,
    "NumOfProducts": num_of_products,
    "HasCrCard": has_cr_card,
    "IsActiveMember": is_active_member,
    "EstimatedSalary": estimated_salaries,
    "Contract": contracts,
    "PaperlessBilling": paperless_billings,
    "PaymentMethod": payment_methods,
    "TechSupport": tech_supports,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
})

# Churn logic: Calculate custom score
score = np.zeros(n_records)
score += (df["Contract"] == "Month-to-month").astype(int) * 3.5
score -= (df["Contract"] == "Two year").astype(int) * 3.0
score -= df["IsActiveMember"] * 2.5
score += (df["TechSupport"] == "No").astype(int) * 1.5
score += (df["Age"] > 45).astype(int) * 1.5
score -= (df["Age"] < 30).astype(int) * 1.0
score += (df["NumOfProducts"] == 1).astype(int) * 0.5
score -= (df["NumOfProducts"] == 2).astype(int) * 2.0
score += (df["NumOfProducts"] >= 3).astype(int) * 2.5
score += (df["MonthlyCharges"] > 75).astype(int) * 1.0
score += (df["Geography"] == "Germany").astype(int) * 1.0
score -= (df["Geography"] == "Spain").astype(int) * 0.5
score += (df["Balance"] > 100000).astype(int) * 0.5
score -= (df["Tenure"] > 5).astype(int) * 0.5

# Base churn decision
churn = (score > 0.5).astype(int)

# Flip exactly 9% of labels randomly to introduce noise
flip_mask = np.random.rand(n_records) < 0.09
churn[flip_mask] = 1 - churn[flip_mask]

df["Churn"] = churn

# Display stats
churn_rate = df["Churn"].mean()
print(f"Dataset generated. Churn rate: {churn_rate:.2%}")

# Create directories
os.makedirs("data", exist_ok=True)
output_path = "data/customer_churn.csv"
df.to_csv(output_path, index=False)
print(f"Dataset saved to {output_path}")

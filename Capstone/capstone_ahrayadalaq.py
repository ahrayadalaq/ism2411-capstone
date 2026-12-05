"""
ISM2411 Capstone — Small Business Loan Portfolio Analysis
Author: Ahraya Dalaq
Date:   12/5/2026

Business Questions:
  1. Which industry brought in the most profit and was it the same in all four regions?
  2. Did profit increase or decrease quarter over quarter? Which quarter had the steepest change?
  3. Are there industries with a disproportionately high share of defaults?

AI Disclosure: I used AI as a helping guide whenever I got confused especially on the part on creating the charts. 
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"  
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names: "Loan Amount" → "loan_amount"
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicates
# Reason: a duplicate row is the same loan booked twice and it will double-count the profit or loss
df = df.drop_duplicates()

# Parse application_date; format="mixed" handles 03/14/2025 and "March 29 2025", 
# and errors="coerce" turns junk like TBD or 2025-13-01 into NaT
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")

# Keep rows with bad dates
# Reason: profit and status are still valid for questions 1 and 3. These rows are excluded 
# only from question 2's quarterly analysis.
print("Unparseable dates (kept, set to NaT):", df["application_date"].isna().sum())

# Convert money columns from text to numbers: "-$84,596.43" → -84596.43
for col in ["loan_amount", "profit"]:
    df[col] = (df[col].str.replace("$", "", regex=False)
                   .str.replace(",", "", regex=False)
                   .astype(float))

# Negative profit is kept on purpose
# Reason: it is the bank's loss on a loan which is what question 3 is about

# Fix industry typos: case and spaces first, then the two misspellings
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})

# Missing region (text): label as "Unknown" rather than drop
# Reason: these loans still count in questions 1 and 3's totals; Unknown is left out of the regional comparison.
df["region"] = df["region"].fillna("Unknown")

# Missing credit_score (number): leave as NaN rather than fill with median
# Reason: credit score is not used in any of my questions, so filling the 91 blanks would add made-up values for no benefit
print("Missing credit scores (left blank):", df["credit_score"].isna().sum())

# Impossible values: 9999 employees is a placeholder, not a small business
# Reason: describe() shows the next highest value is 415
df = df[df["employees"] != 9999]

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["quarter"] = df["application_date"].dt.quarter    # for question 2
df["is_default"] = (df["loan_status"] == "Default").astype(int)  # for question 3

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoan status mix:")
print(df["loan_status"].value_counts())
print(f"\nTotal lent: ${df['loan_amount'].sum():,.0f}")
print(f"Net profit: ${df['profit'].sum():,.0f}")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which industry brought in the most profit and was it the same in all four regions?

# Total profit by industry
q1_total = df.groupby("industry")["profit"].sum().sort_values(ascending=False)
print("\nQ1 - Profit by industry:\n", q1_total)

# Profit by industry and region
q1_region = (df[df["region"] != "Unknown"]
             .pivot_table(index="industry", columns="region",
                          values="profit", aggfunc="sum"))
print("\nQ1 - Profit by industry and region:\n", q1_region.round(0))

plt.figure(figsize=(9, 5))
sns.heatmap(q1_region / 1000, annot=True, fmt=".0f", cmap="RdBu", center=0)
plt.title("Net Profit by Industry and Region ($ thousands)")
plt.xlabel("Region")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q1_profit_industry_region.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Technology led total profit, $ 1,965,365.72, but it was not #1 in every region.
# Professional Services led Central Florida ($670K vs $133K). Restaurants lost money in all four regions.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Did profit increase or decrease quarter over quarter? Which quarter had the steepest change?

# Rows with bad dates have no quarter and are skipped
q2 = df.groupby("quarter")["profit"].sum()
q2_change = q2.diff() 
print("\nQ2 - Profit by quarter:\n", q2)
print("\nQ2 - dollar change from previous quarter:\n", q2_change.round(1))

plt.figure(figsize=(8, 5))
plt.plot(["Q1", "Q2", "Q3", "Q4"], q2 / 1000, marker="o")
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Net Profit by Quarter, 2025 ($ thousands)")
plt.xlabel("Quarter")
plt.ylabel("Net profit ($ thousands)")
plt.tight_layout()
plt.savefig("charts/q2_profit_by_quarter.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Profit did not grow steadily. It fell $1.20M from January-March to April-June,
# then jumped by $2.02M in July-September, the steepest change, and then dropped $0.80M in October-December.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Are there industries with a disproportionately high share of defaults?

# Compare each industry's share of all defaults with its share of all loans
q3 = pd.DataFrame({
    "share_of_loans": df["industry"].value_counts(normalize=True) * 100,
    "share_of_defaults": df[df["is_default"] == 1]["industry"].value_counts(normalize=True) * 100,
})
q3["default_rate"] = df.groupby("industry")["is_default"].mean() * 100
q3 = q3.sort_values("share_of_defaults", ascending=False)
print("\nQ3 - Loan share vs default share (%):\n", q3.round(1))

q3[["share_of_loans", "share_of_defaults"]].plot(kind="bar", figsize=(9, 5))
plt.title("Share of Loans vs. Share of Defaults by Industry")
plt.xlabel("Industry")
plt.ylabel("Percent of total (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(["Share of all loans", "Share of all defaults"])
plt.tight_layout()
plt.savefig("charts/q3_default_share_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Restaurants make up 13.9% of loans but 26.4% of all defaults (19.8% default rate), 
# nearly double their share. Retail and Construction are also overrepresented, while Professional Services,
# Technology, and Healthcare default at about half their loan share.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
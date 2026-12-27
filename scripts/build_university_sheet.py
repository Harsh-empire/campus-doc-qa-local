"""Build Part C deliverables: verified 25 private Indian universities AI-campus scoring.

Outputs inside ../../03_University_Scoring/:
  - India_25_Private_Universities_AI_Campus_Scoring.csv
  - India_25_Private_Universities_AI_Campus_Scoring.xlsx (live Excel formulas + charts)
  - top15_university_scores.png (publication-quality chart)
  - score_breakdown_top5.png (stacked factor breakdown for top 5)
  - University_Scoring_Analysis.md
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT.parent / "03_University_Scoring"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Existing CodingPro partner universities verified on https://codingpro.online (EXCLUDED as net-new targets)
EXCLUDED_PARTNERS = [
    ("JG University", "Ahmedabad, Gujarat", "Listed CodingPro partner (B.Tech CSE / AI & ML)"),
    ("Sanskriti University", "Mathura, Uttar Pradesh", "Listed CodingPro partner (B.Tech CSE AI/ML/DS)"),
    ("Jaipur National University", "Jaipur, Rajasthan", "Listed CodingPro partner"),
    ("Bhagwan Mahavir University", "Surat, Gujarat", "Listed CodingPro partner (CSE AI/DS/Big Data)"),
    ("Rai University", "Ahmedabad, Gujarat", "Listed CodingPro partner (CSE AI/ML)"),
    ("Vidhyadeep University", "Surat, Gujarat", "Listed CodingPro partner (CSE AI/ML/DS)"),
    ("Madhav University", "Sirohi, Rajasthan", "Listed CodingPro partner (AI/ML & Data Science)"),
    ("SAM Global University", "Bhopal, Madhya Pradesh", "Listed CodingPro partner"),
    ("Jagadguru Kripalu University", "Cuttack, Odisha", "Listed CodingPro partner"),
    ("NIILM University", "Kaithal, Haryana", "Listed CodingPro partner"),
]

# Weights (sum = 100%)
WEIGHTS = {
    "scale": 0.25,          # Student / campus enrollment scale (seat revenue & CoE ROI)
    "naac": 0.15,           # Accreditation strength (NAAC grade/CGPA = funding & quality signal)
    "nirf": 0.15,           # National ranking momentum (NIRF 2025 Engineering / University)
    "ai_depth": 0.15,       # Verified dedicated B.Tech AI / DS / ML programs & campus AI focus
    "fee_capacity": 0.15,   # 4-year B.Tech tuition midpoint (fee headroom for B2B CoE bundles)
    "upskill_fit": 0.15,    # Placement ROI upside + buy-vs-build propensity for CodingPro / PlantoOS
}

# All numeric fields verified from NIRF 2025, NAAC, QS/THE, and official university pages (Dec 2026 web verification).
# NOTE: For multi-campus groups, enrollment notes clearly state scope. Fee midpoint is (low + high) / 2 in INR Lakhs.
UNIVERSITIES: List[Dict[str, Any]] = [
    {
        "name": "SRM Institute of Science and Technology (SRMIST)",
        "short": "SRMIST Chennai",
        "city": "Chennai (Kattankulathur)",
        "state": "Tamil Nadu",
        "region": "South",
        "type": "Deemed",
        "est_year": "1985 (deemed 2002)",
        "nirf_eng_2025": "14",
        "nirf_bucket": 14,
        "naac_grade": "A++",
        "naac_cgpa": 3.55,
        "total_students": 60000,
        "ug_eng_note": "~37,775 UG 4-yr (multi-campus NIRF)",
        "fee_low_l": 10.0,
        "fee_high_l": 19.0,
        "median_lpa": 6.20,
        "ai_ds_programs": "Dedicated B.Tech AI & DS; CSE AI/ML & DS specializations",
        "ai_depth_score": 5.0,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "India's largest private Eng intake with ₹6.20L median salary — huge placement-lift ROI from AI interviews/labs and massive seat base for on-device CoEs.",
        "source": "NIRF 2025 Eng #14; NAAC A++ (3.55); Shiksha / NIRF disclosures",
    },
    {
        "name": "Vellore Institute of Technology (VIT)",
        "short": "VIT Vellore",
        "city": "Vellore",
        "state": "Tamil Nadu",
        "region": "South",
        "type": "Deemed",
        "est_year": "1984 (deemed 2001)",
        "nirf_eng_2025": "16",
        "nirf_bucket": 16,
        "naac_grade": "A++",
        "naac_cgpa": 3.66,
        "total_students": 46000,
        "ug_eng_note": "35,957 UG 4-yr (NIRF 2025)",
        "fee_low_l": 7.8,
        "fee_high_l": 19.6,
        "median_lpa": 8.99,
        "ai_ds_programs": "CSE AI & Data Engineering, AI & ML, Data Science",
        "ai_depth_score": 5.0,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "46k+ students across 4 campuses, high cloud-API cost if running AI tutors centrally — textbook case for token-free PlantoOS on-device AI labs.",
        "source": "NIRF 2025 Eng #16; VIT NIRF submission; NAAC A++ (3.66)",
    },
    {
        "name": "Lovely Professional University (LPU)",
        "short": "LPU Phagwara",
        "city": "Phagwara",
        "state": "Punjab",
        "region": "North",
        "type": "State Private",
        "est_year": "2005",
        "nirf_eng_2025": "48",
        "nirf_bucket": 48,
        "naac_grade": "A++",
        "naac_cgpa": 3.68,
        "total_students": 35000,
        "ug_eng_note": "18,640 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 10.0,
        "fee_high_l": 16.0,
        "median_lpa": 8.00,
        "ai_ds_programs": "CSE AI & ML, Data Science specializations",
        "ai_depth_score": 4.5,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "Massive single-campus B.Tech volume (18.6k) + NAAC A++ (3.68) + active industry partnerships make CodingPro AI exams/CoE rollouts fast to deploy at scale.",
        "source": "NIRF 2025 Eng #48; lpu.in NAAC A++ (3.68)",
    },
    {
        "name": "Amrita Vishwa Vidyapeetham",
        "short": "Amrita Coimbatore",
        "city": "Coimbatore",
        "state": "Tamil Nadu",
        "region": "South",
        "type": "Deemed",
        "est_year": "1994 (deemed 2003)",
        "nirf_eng_2025": "23",
        "nirf_bucket": 23,
        "naac_grade": "A++",
        "naac_cgpa": 3.70,
        "total_students": 30000,
        "ug_eng_note": "14,045 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 6.0,
        "fee_high_l": 24.0,
        "median_lpa": 7.24,
        "ai_ds_programs": "Dedicated B.Tech AI & DS across multiple campuses",
        "ai_depth_score": 5.0,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "Strong multi-campus research focus (30k+ learners, NAAC 3.70) — high fit for privacy-preserving PlantoOS AI labs alongside AI interview prep.",
        "source": "NIRF 2025 Eng #23; amrita.edu NIRF filing; NAAC A++ (3.70)",
    },
    {
        "name": "Chandigarh University (CU)",
        "short": "Chandigarh Univ",
        "city": "Mohali (Gharuan)",
        "state": "Punjab",
        "region": "North",
        "type": "State Private",
        "est_year": "2012",
        "nirf_eng_2025": "30",
        "nirf_bucket": 30,
        "naac_grade": "A+",
        "naac_cgpa": 3.28,
        "total_students": 31000,
        "ug_eng_note": "13,509 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 10.0,
        "fee_high_l": 14.5,
        "median_lpa": 8.00,
        "ai_ds_programs": "CSE AI & ML, Data Science specializations",
        "ai_depth_score": 4.5,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "Fast-growing young university (est. 2012) already #30 NIRF Eng with 31k+ students; aggressively invests in industry-backed CoEs and placement branding.",
        "source": "NIRF 2025 Eng #30; cuchd.in NAAC A+ (3.28)",
    },
    {
        "name": "Amity University, Noida",
        "short": "Amity Noida",
        "city": "Noida",
        "state": "Uttar Pradesh",
        "region": "North",
        "type": "State Private",
        "est_year": "2005",
        "nirf_eng_2025": "Eng #37 (Univ #22)",
        "nirf_bucket": 22,
        "naac_grade": "A+",
        "naac_cgpa": 3.27,
        "total_students": 32000,
        "ug_eng_note": "5,062 UG 4-yr Eng (Noida main campus NIRF)",
        "fee_low_l": 9.1,
        "fee_high_l": 19.2,
        "median_lpa": 6.00,
        "ai_ds_programs": "B.Tech AI, Data Science, CSE AI & ML",
        "ai_depth_score": 4.5,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "NCR flagship with multi-campus expansion network; ₹6.00L median offers clear placement-lift narrative for CodingPro AI Campus + enterprise PlantoOS.",
        "source": "NIRF 2025 Eng #37; amity.edu NAAC A+ (3.27)",
    },
    {
        "name": "Kalinga Institute of Industrial Technology (KIIT)",
        "short": "KIIT Bhubaneswar",
        "city": "Bhubaneswar",
        "state": "Odisha",
        "region": "East",
        "type": "Deemed",
        "est_year": "1992 (deemed 2004)",
        "nirf_eng_2025": "36",
        "nirf_bucket": 36,
        "naac_grade": "A++",
        "naac_cgpa": 3.52,
        "total_students": 23000,
        "ug_eng_note": "~12,500–13,000 UG 4-yr Eng",
        "fee_low_l": 14.0,
        "fee_high_l": 17.6,
        "median_lpa": 7.40,
        "ai_ds_programs": "CSE AI, Data Science specializations",
        "ai_depth_score": 4.5,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "East India anchor campus with strong tuition headroom (₹15.8L mid) and 12.5k+ engineering cohort; complements CodingPro's existing Odisha foothold.",
        "source": "NIRF 2025 Eng #36; NAAC A++ (3.52); nirfrank",
    },
    {
        "name": "Manipal Academy of Higher Education (MAHE / MIT)",
        "short": "MAHE / MIT Manipal",
        "city": "Manipal",
        "state": "Karnataka",
        "region": "South",
        "type": "Deemed",
        "est_year": "1953 (deemed 1993)",
        "nirf_eng_2025": "Eng #59 (Univ #3)",
        "nirf_bucket": 3,
        "naac_grade": "A++",
        "naac_cgpa": 3.65,
        "total_students": 25000,
        "ug_eng_note": "8,226 MIT B.Tech (NIRF 2025)",
        "fee_low_l": 18.0,
        "fee_high_l": 24.4,
        "median_lpa": 8.50,
        "ai_ds_programs": "B.Tech AI & ML, Data Science & Engineering",
        "ai_depth_score": 5.0,
        "product_fit": "PlantoOS On-Device AI Lab",
        "why_fit": "Premier Univ #3 brand with ₹21.2L fee headroom and deep research appetite — ideal flagship lighthouse customer for HP/PlantoOS on-device AI CoE.",
        "source": "NIRF 2025 Univ #3 / Eng #59; manipal.edu NAAC A++ (3.65)",
    },
    {
        "name": "Parul University",
        "short": "Parul Vadodara",
        "city": "Vadodara",
        "state": "Gujarat",
        "region": "West",
        "type": "State Private",
        "est_year": "2015",
        "nirf_eng_2025": "Univ 101–150",
        "nirf_bucket": 125,
        "naac_grade": "A++",
        "naac_cgpa": 3.55,
        "total_students": 36000,
        "ug_eng_note": "36k–39k THE baseline (broader trust higher)",
        "fee_low_l": 6.7,
        "fee_high_l": 15.4,
        "median_lpa": 5.50,
        "ai_ds_programs": "B.Tech CSE AI, ML & Data Science tracks",
        "ai_depth_score": 4.0,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "Massive Gujarat footprint right beside CodingPro's existing Ahmedabad/Surat partners; NAAC A++ + ₹5.5L median = prime volume expansion target.",
        "source": "paruluniversity.ac.in NAAC A++ (3.55); THE student baseline; NIRF 2025 Univ 101–150",
    },
    {
        "name": "Symbiosis International University (SIU / SIT Pune)",
        "short": "Symbiosis (SIT Pune)",
        "city": "Pune",
        "state": "Maharashtra",
        "region": "West",
        "type": "Deemed",
        "est_year": "1971 (deemed 2002)",
        "nirf_eng_2025": "Eng #46 (Univ #24)",
        "nirf_bucket": 24,
        "naac_grade": "A++",
        "naac_cgpa": 3.56,
        "total_students": 18000,
        "ug_eng_note": "2,369 SIT B.Tech (NIRF 2025)",
        "fee_low_l": 13.0,
        "fee_high_l": 16.8,
        "median_lpa": 9.32,
        "ai_ds_programs": "Dedicated B.Tech AI & ML at SIT Pune",
        "ai_depth_score": 4.5,
        "product_fit": "PlantoOS On-Device AI Lab",
        "why_fit": "Strong Pune IT corridor reputation + NAAC 3.56 + multi-city campuses make SIU a high-margin West India enterprise AI lab partner.",
        "source": "NIRF 2025 Eng #46 / Univ #24; sitpune.edu.in; NAAC A++ (3.56)",
    },
    {
        "name": "Siksha 'O' Anusandhan (SOA)",
        "short": "SOA Bhubaneswar",
        "city": "Bhubaneswar",
        "state": "Odisha",
        "region": "East",
        "type": "Deemed",
        "est_year": "1996 (deemed 2007)",
        "nirf_eng_2025": "22",
        "nirf_bucket": 22,
        "naac_grade": "A++",
        "naac_cgpa": 3.88,
        "total_students": 14500,
        "ug_eng_note": "12,597 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 12.6,
        "fee_high_l": 13.4,
        "median_lpa": 6.00,
        "ai_ds_programs": "CSE AI & ML, Data Science",
        "ai_depth_score": 4.0,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "Highest NAAC CGPA in cohort (3.88) + 12.6k engineering base; ₹6.0L NIRF Eng median leaves strong room for AI placement readiness tools.",
        "source": "NIRF 2025 Eng #22; soa.ac.in NAAC A++ (3.88); nirfrank",
    },
    {
        "name": "KL University (KLEF)",
        "short": "KL Univ AP",
        "city": "Vaddeswaram",
        "state": "Andhra Pradesh",
        "region": "South",
        "type": "Deemed",
        "est_year": "1980 (deemed 2009)",
        "nirf_eng_2025": "35",
        "nirf_bucket": 35,
        "naac_grade": "A++",
        "naac_cgpa": 3.57,
        "total_students": 14500,
        "ug_eng_note": "12,857 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 10.5,
        "fee_high_l": 13.1,
        "median_lpa": 6.80,
        "ai_ds_programs": "Dedicated B.Tech AI & DS",
        "ai_depth_score": 4.5,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "Nearly 90% of enrollment is UG engineering (12.8k!) — extremely dense technical buyer profile for campus-wide CodingPro AI labs and mock interviews.",
        "source": "NIRF 2025 Eng #35; kluniversity.in NIRF filing; NAAC A++ (3.57)",
    },
    {
        "name": "Thapar Institute of Engineering & Technology (TIET)",
        "short": "Thapar Patiala",
        "city": "Patiala",
        "state": "Punjab",
        "region": "North",
        "type": "Deemed",
        "est_year": "1956",
        "nirf_eng_2025": "29",
        "nirf_bucket": 29,
        "naac_grade": "A++",
        "naac_cgpa": 3.68,
        "total_students": 11000,
        "ug_eng_note": "10,095 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 22.0,
        "fee_high_l": 26.0,
        "median_lpa": 11.89,
        "ai_ds_programs": "Dedicated B.E. AI & DS",
        "ai_depth_score": 4.5,
        "product_fit": "PlantoOS On-Device AI Lab",
        "why_fit": "Top-30 engineering pedigree, ₹24L fee headroom, 10k B.E. students — best pitched PlantoOS private research CoE rather than remedial coding.",
        "source": "NIRF 2025 Eng #29 (official PDF); NAAC A++ (3.68)",
    },
    {
        "name": "Galgotias University",
        "short": "Galgotias Gr Noida",
        "city": "Greater Noida",
        "state": "Uttar Pradesh",
        "region": "North",
        "type": "State Private",
        "est_year": "2011",
        "nirf_eng_2025": "Eng 101–150",
        "nirf_bucket": 125,
        "naac_grade": "A+",
        "naac_cgpa": 3.37,
        "total_students": 30000,
        "ug_eng_note": "3,615 sanctioned Eng UG intake/yr (NIRF)",
        "fee_low_l": 8.36,
        "fee_high_l": 13.78,
        "median_lpa": 5.08,
        "ai_ds_programs": "CSE AI & ML, Data Science specializations",
        "ai_depth_score": 4.0,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "High-volume NCR growth engine (3.6k+ Eng intake/yr) eager to boost placement medians above ₹5.1L — bullseye ICP for CodingPro AI Campus.",
        "source": "NIRF 2025 Eng 101–150; NAAC A+ (3.37); galgotiasuniversity.edu.in",
    },
    {
        "name": "JAIN (Deemed-to-be University)",
        "short": "JAIN Bangalore",
        "city": "Bangalore",
        "state": "Karnataka",
        "region": "South",
        "type": "Deemed",
        "est_year": "1990 (deemed 2009)",
        "nirf_eng_2025": "Eng #84 (Univ #62)",
        "nirf_bucket": 62,
        "naac_grade": "A++",
        "naac_cgpa": 3.71,
        "total_students": 19500,
        "ug_eng_note": "~891 graduating Eng cohort",
        "fee_low_l": 8.0,
        "fee_high_l": 17.0,
        "median_lpa": 7.80,
        "ai_ds_programs": "B.Tech CSE AI & ML, Data Science",
        "ai_depth_score": 4.0,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "NAAC 3.71 + Bangalore tech-ecosystem proximity + competitive push from Univ #62 into Top 50 make it fast for local pilot CoEs.",
        "source": "NIRF 2025 Eng #84 / Univ #62; NAAC A++ (3.71)",
    },
    {
        "name": "Saveetha Institute of Medical & Technical Sciences (SIMATS)",
        "short": "SIMATS Chennai",
        "city": "Chennai",
        "state": "Tamil Nadu",
        "region": "South",
        "type": "Deemed",
        "est_year": "1988 (deemed 2005)",
        "nirf_eng_2025": "Eng #45 (Univ #13)",
        "nirf_bucket": 13,
        "naac_grade": "A++",
        "naac_cgpa": 3.66,
        "total_students": 14000,
        "ug_eng_note": "Large Saveetha School of Eng intake",
        "fee_low_l": 8.0,
        "fee_high_l": 18.0,
        "median_lpa": 4.50,
        "ai_ds_programs": "B.Tech CSE AI & DS",
        "ai_depth_score": 4.0,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "Ranked #13 Univ nationally yet Eng median sits at ~₹4.5L — glaring ROI pitch for CodingPro AI coding/interview readiness.",
        "source": "NIRF 2025 Eng #45 / Univ #13; NAAC A++ (3.66)",
    },
    {
        "name": "Christ (Deemed to be University)",
        "short": "Christ Bangalore",
        "city": "Bangalore",
        "state": "Karnataka",
        "region": "South",
        "type": "Deemed",
        "est_year": "1969 (deemed 2008)",
        "nirf_eng_2025": "Eng #76 (Univ #63)",
        "nirf_bucket": 63,
        "naac_grade": "A+",
        "naac_cgpa": 3.42,
        "total_students": 30000,
        "ug_eng_note": "2,684 UG 4-yr Eng (Kengeri campus NIRF)",
        "fee_low_l": 8.8,
        "fee_high_l": 13.8,
        "median_lpa": 5.00,
        "ai_ds_programs": "B.Tech AI & ML / Data Science",
        "ai_depth_score": 4.0,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "30k+ multi-campus Bangalore brand expanding engineering; ₹5.0L Eng median offers strong upskilling story for AI labs + mock interviews.",
        "source": "NIRF 2025 Eng #76 / Univ #63; christuniversity.in NAAC A+ (3.42)",
    },
    {
        "name": "UPES",
        "short": "UPES Dehradun",
        "city": "Dehradun",
        "state": "Uttarakhand",
        "region": "North",
        "type": "State Private",
        "est_year": "2003",
        "nirf_eng_2025": "43",
        "nirf_bucket": 43,
        "naac_grade": "A",
        "naac_cgpa": 3.02,
        "total_students": 19100,
        "ug_eng_note": "~6,453 Eng UG (NIRF 2025)",
        "fee_low_l": 15.72,
        "fee_high_l": 22.4,
        "median_lpa": 6.63,
        "ai_ds_programs": "B.Tech CS (AI & ML, Data Science)",
        "ai_depth_score": 4.0,
        "product_fit": "Dual Fit: CodingPro + PlantoOS",
        "why_fit": "High B.Tech tuition (₹19.1L mid) signals premium budget capacity; pairing domain labs (energy/law/CS) with on-device PlantoOS fits data privacy needs.",
        "source": "NIRF 2025 Eng #43 / Univ #45; upes.ac.in; NAAC A (3.02)",
    },
    {
        "name": "Chitkara University",
        "short": "Chitkara Punjab",
        "city": "Rajpura",
        "state": "Punjab",
        "region": "North",
        "type": "State Private",
        "est_year": "2010",
        "nirf_eng_2025": "Eng #89 (Univ #78)",
        "nirf_bucket": 78,
        "naac_grade": "A+",
        "naac_cgpa": 3.26,
        "total_students": 17000,
        "ug_eng_note": "11,510 UG 4-yr (NIRF 2025 Overall)",
        "fee_low_l": 7.8,
        "fee_high_l": 10.5,
        "median_lpa": 6.40,
        "ai_ds_programs": "B.E. AI & Data Science specializations",
        "ai_depth_score": 4.0,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "High-proportion 4-yr UG tech body (11.5k), strong industry-tied pedagogy, clear motivation to climb NIRF Eng #89 -> Top 50.",
        "source": "NIRF 2025 Eng #89 / Univ #78; NAAC A+ (3.26)",
    },
    {
        "name": "Graphic Era University",
        "short": "Graphic Era Dehradun",
        "city": "Dehradun",
        "state": "Uttarakhand",
        "region": "North",
        "type": "Deemed",
        "est_year": "1993 (deemed 2008)",
        "nirf_eng_2025": "Eng #52 (Univ #48)",
        "nirf_bucket": 48,
        "naac_grade": "A+",
        "naac_cgpa": 3.29,
        "total_students": 13700,
        "ug_eng_note": "1,500 UG 4-yr intake/yr (NIRF)",
        "fee_low_l": 8.0,
        "fee_high_l": 16.0,
        "median_lpa": 5.75,
        "ai_ds_programs": "B.Tech CSE AI & ML, Data Science",
        "ai_depth_score": 4.0,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "Fast-rising Uttarakhand hub (Eng #52) with affordable fee headroom and placement-driven leadership aligned to AI-enabled exams.",
        "source": "NIRF 2025 Eng #52 / Univ #48; QS profile; NAAC A+ (3.29)",
    },
    {
        "name": "Sharda University",
        "short": "Sharda Gr Noida",
        "city": "Greater Noida",
        "state": "Uttar Pradesh",
        "region": "North",
        "type": "State Private",
        "est_year": "2009",
        "nirf_eng_2025": "Eng 101–150",
        "nirf_bucket": 125,
        "naac_grade": "A+",
        "naac_cgpa": 3.27,
        "total_students": 18000,
        "ug_eng_note": "3,030 UG 4-yr approved intake (NIRF)",
        "fee_low_l": 6.48,
        "fee_high_l": 12.54,
        "median_lpa": 4.80,
        "ai_ds_programs": "B.Tech CSE AI & ML, Data Science",
        "ai_depth_score": 3.5,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "18k+ multi-disciplinary campus with high international student mix in NCR; CodingPro offers turnkey AI labs + placement support.",
        "source": "NIRF 2025 Eng 101–150; NAAC A+ (3.27); Wikipedia/NIRF intake",
    },
    {
        "name": "Kalasalingam Academy of Research & Education (KARE)",
        "short": "KARE Krishnankoil",
        "city": "Krishnankoil",
        "state": "Tamil Nadu",
        "region": "South",
        "type": "Deemed",
        "est_year": "1984 (deemed 2006)",
        "nirf_eng_2025": "33",
        "nirf_bucket": 33,
        "naac_grade": "A++",
        "naac_cgpa": 3.51,
        "total_students": 11200,
        "ug_eng_note": "6,573 UG 4-yr Eng (NIRF 2025)",
        "fee_low_l": 4.0,
        "fee_high_l": 7.8,
        "median_lpa": 6.10,
        "ai_ds_programs": "Dedicated B.Tech AI & DS, CSE AI/ML",
        "ai_depth_score": 4.5,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "Strong NIRF #33 punch-above-weight engineering campus in Tier-3 TN — token-free offline/on-device labs directly solve bandwidth & API-cost constraints.",
        "source": "NIRF 2025 Eng #33; kalasalingam.ac.in; NAAC A++ (3.51)",
    },
    {
        "name": "SASTRA Deemed University",
        "short": "SASTRA Thanjavur",
        "city": "Thanjavur",
        "state": "Tamil Nadu",
        "region": "South",
        "type": "Deemed",
        "est_year": "1984 (deemed 2001)",
        "nirf_eng_2025": "40",
        "nirf_bucket": 40,
        "naac_grade": "A++",
        "naac_cgpa": 3.76,
        "total_students": 12000,
        "ug_eng_note": "~7,000–7,500 UG 4-yr Eng",
        "fee_low_l": 6.8,
        "fee_high_l": 7.2,
        "median_lpa": 7.60,
        "ai_ds_programs": "B.Tech CSE AI & DS / Data Science & AI",
        "ai_depth_score": 4.5,
        "product_fit": "PlantoOS On-Device AI Lab",
        "why_fit": "NAAC 3.76 rigor + low fees (₹7L total) mean tight OPEX — zero-token-fee on-device PlantoOS labs fit budget discipline better than cloud AI.",
        "source": "NIRF 2025 Eng #40; sastra.edu NAAC A++ (3.76)",
    },
    {
        "name": "GLA University",
        "short": "GLA Mathura",
        "city": "Mathura",
        "state": "Uttar Pradesh",
        "region": "North",
        "type": "State Private",
        "est_year": "2010",
        "nirf_eng_2025": "Eng 151–200 (Univ 101–150)",
        "nirf_bucket": 125,
        "naac_grade": "A+",
        "naac_cgpa": 3.46,
        "total_students": 15000,
        "ug_eng_note": "9,095 UG 4-yr (NIRF 2025 Overall)",
        "fee_low_l": 7.9,
        "fee_high_l": 10.88,
        "median_lpa": 5.00,
        "ai_ds_programs": "B.Tech CSE AI & ML, Data Science",
        "ai_depth_score": 3.5,
        "product_fit": "CodingPro AI Campus + CoE",
        "why_fit": "9k+ UG 4-yr scale in Mathura (same city cluster as partner Sanskriti Univ!) with NAAC A+ (3.46) — ideal regional sales expansion win.",
        "source": "NIRF 2025 Eng 151–200; gla.ac.in NIRF filing; NAAC A+ (3.46)",
    },
    {
        "name": "PES University",
        "short": "PES Bangalore",
        "city": "Bangalore",
        "state": "Karnataka",
        "region": "South",
        "type": "State Private",
        "est_year": "1972 (univ 2013)",
        "nirf_eng_2025": "Eng 101–150",
        "nirf_bucket": 125,
        "naac_grade": "A+",
        "naac_cgpa": 3.34,
        "total_students": 12000,
        "ug_eng_note": "~7,500–8,000 UG on-campus",
        "fee_low_l": 18.0,
        "fee_high_l": 22.8,
        "median_lpa": 13.05,
        "ai_ds_programs": "B.Tech CSE (AI & ML)",
        "ai_depth_score": 4.5,
        "product_fit": "PlantoOS On-Device AI Lab",
        "why_fit": "High ₹13.05L median & strong Bangalore CS talent = less urgency for CodingPro remedial prep, strong target for PlantoOS edge-AI capstone labs.",
        "source": "NIRF 2025 Eng 101–150; NAAC A+ (3.34); collegeandfees/NIRF",
    },
]

assert len(UNIVERSITIES) == 25, f"Expected 25 universities, got {len(UNIVERSITIES)}"


def scale_score(students: int) -> float:
    if students >= 40000:
        return 5.0
    if students >= 25000:
        return 4.2
    if students >= 15000:
        return 3.4
    if students >= 10000:
        return 2.6
    return 1.8


def naac_score(cgpa: float) -> float:
    if cgpa >= 3.65:
        return 5.0
    if cgpa >= 3.51:
        return 4.5
    if cgpa >= 3.35:
        return 4.0
    if cgpa >= 3.25:
        return 3.5
    if cgpa >= 3.00:
        return 3.0
    return 2.0


def nirf_score(bucket: int) -> float:
    if bucket <= 30:
        return 5.0
    if bucket <= 60:
        return 4.4
    if bucket <= 100:
        return 3.8
    if bucket <= 150:
        return 3.2
    return 2.6


def fee_capacity_score(mid_l: float) -> float:
    if mid_l >= 18.0:
        return 5.0
    if mid_l >= 14.0:
        return 4.4
    if mid_l >= 11.0:
        return 3.8
    if mid_l >= 8.0:
        return 3.0
    return 2.2


def upskill_fit_score(median_lpa: float) -> float:
    # Sweet spot for CodingPro AI interviews / exams / CoE ROI is Rs 5.0-8.5 LPA median
    if 5.0 <= median_lpa <= 8.5:
        return 5.0
    if 8.5 < median_lpa <= 11.0:
        return 4.2
    if 4.0 <= median_lpa < 5.0:
        return 3.8
    return 3.0  # >11 LPA: lower urgency for placement prep, still fits PlantoOS labs


def compute_scores() -> List[Dict[str, Any]]:
    enriched = []
    for u in UNIVERSITIES:
        fee_mid = round((u["fee_low_l"] + u["fee_high_l"]) / 2.0, 2)
        s_scale = scale_score(u["total_students"])
        s_naac = naac_score(u["naac_cgpa"])
        s_nirf = nirf_score(u["nirf_bucket"])
        s_ai = u["ai_depth_score"]
        s_fee = fee_capacity_score(fee_mid)
        s_up = upskill_fit_score(u["median_lpa"])
        total = round(
            20.0 * (
                s_scale * WEIGHTS["scale"]
                + s_naac * WEIGHTS["naac"]
                + s_nirf * WEIGHTS["nirf"]
                + s_ai * WEIGHTS["ai_depth"]
                + s_fee * WEIGHTS["fee_capacity"]
                + s_up * WEIGHTS["upskill_fit"]
            ),
            2,
        )
        enriched.append({
            **u,
            "fee_mid_l": fee_mid,
            "s_scale": s_scale,
            "s_naac": s_naac,
            "s_nirf": s_nirf,
            "s_ai": s_ai,
            "s_fee": s_fee,
            "s_upskill": s_up,
            "total_score": total,
        })
    enriched.sort(key=lambda x: (-x["total_score"], -x["total_students"], x["name"]))
    for rank, row in enumerate(enriched, start=1):
        row["rank"] = rank
    return enriched


def write_csv(rows: List[Dict[str, Any]]) -> Path:
    path = OUT_DIR / "India_25_Private_Universities_AI_Campus_Scoring.csv"
    cols = [
        "rank", "name", "city", "state", "region", "type", "est_year",
        "nirf_eng_2025", "naac_grade", "naac_cgpa", "total_students", "ug_eng_note",
        "fee_low_l", "fee_high_l", "fee_mid_l", "median_lpa", "ai_ds_programs",
        "s_scale", "s_naac", "s_nirf", "s_ai", "s_fee", "s_upskill",
        "total_score", "product_fit", "why_fit", "source",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    return path


def write_charts(rows: List[Dict[str, Any]]) -> None:
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})

    # Chart 1: Top 15 horizontal bar chart
    top15 = list(reversed(rows[:15]))
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    colors = []
    for r in top15:
        if "Dual" in r["product_fit"]:
            colors.append("#0f766e")
        elif "CodingPro" in r["product_fit"]:
            colors.append("#2563eb")
        else:
            colors.append("#7c3aed")
    bars = ax.barh([r["short"] for r in top15], [r["total_score"] for r in top15], color=colors, edgecolor="none", height=0.68)
    for b, r in zip(bars, top15):
        ax.text(b.get_width() + 0.6, b.get_y() + b.get_height() / 2, f"{r['total_score']:.1f}", va="center", fontweight="bold", fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Weighted AI-Campus Fit Score (out of 100)")
    ax.set_title("Top 15 Net-New Private Universities in India — AI-Enabled Campus Fit Score", fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color="#0f766e", label="Dual Fit: CodingPro + PlantoOS"),
        Patch(color="#2563eb", label="CodingPro AI Campus + CoE"),
        Patch(color="#7c3aed", label="PlantoOS On-Device AI Lab"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "top15_university_scores.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Stacked factor contribution for Top 5
    top5 = rows[:5]
    labels = [r["short"] for r in top5]
    comps = [
        ("Scale (25%)", [r["s_scale"] * WEIGHTS["scale"] * 20 for r in top5], "#0ea5e9"),
        ("NAAC (15%)", [r["s_naac"] * WEIGHTS["naac"] * 20 for r in top5], "#14b8a6"),
        ("NIRF (15%)", [r["s_nirf"] * WEIGHTS["nirf"] * 20 for r in top5], "#6366f1"),
        ("AI/DS Depth (15%)", [r["s_ai"] * WEIGHTS["ai_depth"] * 20 for r in top5], "#f59e0b"),
        ("Fee Capacity (15%)", [r["s_fee"] * WEIGHTS["fee_capacity"] * 20 for r in top5], "#10b981"),
        ("Placement/ROI Fit (15%)", [r["s_upskill"] * WEIGHTS["upskill_fit"] * 20 for r in top5], "#ec4899"),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bottom = np.zeros(len(top5))
    for name, vals, col in comps:
        arr = np.array(vals)
        ax.bar(labels, arr, bottom=bottom, label=name, color=col, width=0.55)
        bottom += arr
    for i, total in enumerate(bottom):
        ax.text(i, total + 1.1, f"{total:.1f}", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Contribution to Total Score (pts)")
    ax.set_title("Top 5 Target Universities — Weighted Factor Breakdown", fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "score_breakdown_top5.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_excel(rows: List[Dict[str, Any]]) -> Path:
    path = OUT_DIR / "India_25_Private_Universities_AI_Campus_Scoring.xlsx"
    wb = openpyxl.Workbook()

    navy_fill = PatternFill("solid", fgColor="0F172A")
    teal_fill = PatternFill("solid", fgColor="0F766E")
    light_fill = PatternFill("solid", fgColor="F1F5F9")
    white_bold = Font(color="FFFFFF", bold=True, size=10)
    title_font = Font(color="0F172A", bold=True, size=14)
    bold = Font(bold=True, size=10)

    # Sheet 1: Executive Summary & Weights
    ws1 = wb.active
    ws1.title = "Executive Summary"
    ws1["A1"] = "25 Net-New Private Universities in India — AI-Enabled Campus Scoring"
    ws1["A1"].font = title_font
    ws1["A2"] = "Prepared for Reducate.ai (CodingPro) & Planto.ai (PlantoOS) · Public data only (NIRF 2025, NAAC, QS/THE, official sites)"
    ws1["A2"].font = Font(italic=True, color="475569", size=10)

    ws1["A4"] = "Scoring Feature"
    ws1["B4"] = "Weight"
    ws1["C4"] = "Scale (1–5)"
    ws1["D4"] = "Why It Matters for Reducate.ai / Planto.ai"
    for col in range(1, 5):
        c = ws1.cell(4, col)
        c.fill = navy_fill
        c.font = white_bold
        c.alignment = Alignment(horizontal="left", vertical="center")

    rubric = [
        ("Student / Enrollment Scale", WEIGHTS["scale"], "40k+=5 | 25–39k=4.2 | 15–24k=3.4 | 10–14k=2.6 | <10k=1.8", "Drives seat-licensing volume and unit economics of an AI Centre of Excellence."),
        ("Accreditation (NAAC CGPA)", WEIGHTS["naac"], ">=3.65=5 | 3.51–3.64=4.5 | 3.35–3.50=4 | 3.25–3.34=3.5 | >=3.0=3", "NAAC A+/A++ VCs actively invest in AI labs to protect next-cycle grades."),
        ("NIRF 2025 Momentum", WEIGHTS["nirf"], "Best of Eng/Univ rank: <=30=5 | 31–60=4.4 | 61–100=3.8 | 101–150=3.2 | 151+=2.6", "Ranked private campuses compete fiercely to move up NIRF Engineering/University tables."),
        ("AI / Data Science Depth", WEIGHTS["ai_depth"], "Manual 1–5 from verified B.Tech AI/DS/ML programs", "Confirms existing faculty/dean buy-in for AI/DS specializations & lab expansion."),
        ("Fee Capacity (4-yr Midpoint)", WEIGHTS["fee_capacity"], ">=₹18L=5 | ₹14–17.9L=4.4 | ₹11–13.9L=3.8 | ₹8–10.9L=3 | <₹8L=2.2", "Higher tuition headroom supports bundled CoE / virtual lab / on-device OS margins."),
        ("Placement Upside & Fit", WEIGHTS["upskill_fit"], "₹5–8.5L=5 | ₹8.5–11L=4.2 | ₹4–4.9L=3.8 | >₹11L=3.0", "Captures ROI lift from CodingPro AI interviews/exams vs build-in-house Tier-1 campuses."),
    ]
    for i, (feat, wt, sc, why) in enumerate(rubric, start=5):
        ws1.cell(i, 1, feat).font = bold
        c_wt = ws1.cell(i, 2, wt)
        c_wt.number_format = "0%"
        ws1.cell(i, 3, sc)
        ws1.cell(i, 4, why)
        if i % 2 == 1:
            for col in range(1, 5):
                ws1.cell(i, col).fill = light_fill

    ws1.cell(11, 1, "TOTAL WEIGHT").font = bold
    c_tot = ws1.cell(11, 2, "=SUM(B5:B10)")
    c_tot.number_format = "0%"
    c_tot.font = bold

    ws1["A13"] = "Key Insights"
    ws1["A13"].font = Font(bold=True, size=11, color="0F766E")
    top5_str = ", ".join(f"{r['rank']}) {r['short']} ({r['total_score']:.1f})" for r in rows[:5])
    insights = [
        "• All 10 existing CodingPro partner universities (verified on codingpro.online) were EXCLUDED so all 25 rows are net-new prospects.",
        f"• Top 5 targets (best-of Eng/Univ NIRF 2025 rule): {top5_str}.",
    ]
    ws1["A14"] = insights[0]
    ws1["A15"] = insights[1]
    ws1["A16"] = '=CONCATENATE("• Cohort averages — Mean Score: ", TEXT(AVERAGE(\'Top 25 Ranked\'!W2:W26),"0.0"), " | Total Students Covered: ", TEXT(SUM(\'Top 25 Ranked\'!K2:K26),"#,##0"), " | Dual-Fit Targets: ", COUNTIF(\'Top 25 Ranked\'!X2:X26,"*Dual*"))'

    ws1["A18"] = "Regional Breakdown"
    ws1["A18"].font = bold
    for idx, reg in enumerate(["South", "North", "East", "West"], start=19):
        ws1.cell(idx, 1, reg)
        ws1.cell(idx, 2, f"=COUNTIF('Top 25 Ranked'!E2:E26, \"{reg}\")")

    ws1.column_dimensions["A"].width = 30
    ws1.column_dimensions["B"].width = 12
    ws1.column_dimensions["C"].width = 48
    ws1.column_dimensions["D"].width = 66

    # Sheet 2: Top 25 Ranked (with LIVE Excel weighted formula!)
    ws2 = wb.create_sheet("Top 25 Ranked")
    headers = [
        "Rank", "University", "City", "State", "Region", "Type", "Established",
        "NIRF 2025", "NAAC Grade", "NAAC CGPA", "Est. Total Students", "UG Eng Note",
        "Fee Low (₹L)", "Fee High (₹L)", "Fee Mid (₹L)", "Median Salary (₹LPA)",
        "Scale (1-5)", "NAAC (1-5)", "NIRF (1-5)", "AI/DS (1-5)", "Fee Cap (1-5)", "Upskill Fit (1-5)",
        "Weighted Score (/100)", "Product Fit", "AI/DS Programs", "Why It Fits", "Public Source",
    ]
    for col_i, h in enumerate(headers, start=1):
        c = ws2.cell(1, col_i, h)
        c.fill = navy_fill
        c.font = white_bold
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
    ws2.row_dimensions[1].height = 30

    for idx, r in enumerate(rows, start=2):
        vals = [
            r["rank"], r["name"], r["city"], r["state"], r["region"], r["type"], r["est_year"],
            r["nirf_eng_2025"], r["naac_grade"], r["naac_cgpa"], r["total_students"], r["ug_eng_note"],
            r["fee_low_l"], r["fee_high_l"], f"=ROUND((M{idx}+N{idx})/2,2)", r["median_lpa"],
            r["s_scale"], r["s_naac"], r["s_nirf"], r["s_ai"], r["s_fee"], r["s_upskill"],
            f"=ROUND(20*(Q{idx}*'Executive Summary'!$B$5+R{idx}*'Executive Summary'!$B$6+S{idx}*'Executive Summary'!$B$7+T{idx}*'Executive Summary'!$B$8+U{idx}*'Executive Summary'!$B$9+V{idx}*'Executive Summary'!$B$10),2)",
            r["product_fit"], r["ai_ds_programs"], r["why_fit"], r["source"],
        ]
        for col_i, val in enumerate(vals, start=1):
            cell = ws2.cell(idx, col_i, val)
            if idx % 2 == 1:
                cell.fill = light_fill
            cell.alignment = Alignment(vertical="top", wrap_text=(col_i in {2, 12, 24, 25, 26, 27}))
            if col_i == 11:
                cell.number_format = "#,##0"
            if col_i in {13, 14, 15, 16, 23}:
                cell.number_format = "0.00"
        if r["rank"] <= 5:
            ws2.cell(idx, 23).font = Font(bold=True, color="0F766E")

    widths = [6, 38, 18, 14, 9, 13, 18, 14, 10, 10, 14, 28, 10, 10, 10, 13, 9, 9, 9, 9, 9, 10, 14, 26, 30, 44, 34]
    for ci, w in enumerate(widths, start=1):
        ws2.column_dimensions[get_column_letter(ci)].width = w
    ws2.freeze_panes = "C2"

    # Native Excel Bar Chart on Executive Summary for Top 10
    chart = BarChart()
    chart.type = "bar"
    chart.title = "Top 10 Target Universities — Weighted AI-Campus Fit Score (/100)"
    chart.y_axis.title = None
    chart.x_axis.title = "Score (/100)"
    data_ref = Reference(ws2, min_col=23, min_row=1, max_row=11)
    cats_ref = Reference(ws2, min_col=2, min_row=2, max_row=11)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.legend = None
    chart.y_axis.scaling.orientation = "maxMin"
    chart.width = 22
    chart.height = 11
    ws1.add_chart(chart, "A25")

    # Sheet 3: Excluded Existing Partners
    ws3 = wb.create_sheet("Excluded Partners (10)")
    for ci, h in enumerate(["Existing CodingPro Partner", "Location", "Public Verification Note"], start=1):
        c = ws3.cell(1, ci, h)
        c.fill = teal_fill
        c.font = white_bold
    for ri, (name, loc, note) in enumerate(EXCLUDED_PARTNERS, start=2):
        ws3.cell(ri, 1, name).font = bold
        ws3.cell(ri, 2, loc)
        ws3.cell(ri, 3, note)
    ws3.column_dimensions["A"].width = 34
    ws3.column_dimensions["B"].width = 26
    ws3.column_dimensions["C"].width = 50

    wb.save(path)
    return path


def write_markdown(rows: List[Dict[str, Any]]) -> Path:
    path = OUT_DIR / "University_Scoring_Analysis.md"
    top5 = rows[:5]
    total_students = sum(r["total_students"] for r in rows)

    lines = [
        "# Part C — Scored List of 25 Private Universities in India for an AI-Enabled Campus",
        "",
        "**Prepared for:** Reducate.ai (`codingpro.online`) & Planto.ai (`planto.ai`)  ",
        "**Data Rule:** Public data only (NIRF 2025 official reports & listings, NAAC grades/CGPAs, QS/THE profiles, official university pages). **Zero schools or universities were contacted.**  ",
        f"**Addressable Student Pool (Top 25 combined):** ~**{total_students:,}** students across 4 regions.",
        "",
        "---",
        "",
        "## 1. Strategic Exclusion: 10 Existing CodingPro Partner Universities",
        "",
        "Before selecting 25 targets, I reviewed `codingpro.online` and **excluded all 10 publicly listed existing partner universities** so every row in this list represents a **net-new expansion prospect**:",
        "",
        "> JG University (Ahmedabad) · Sanskriti University (Mathura) · Jaipur National University (Jaipur) · Bhagwan Mahavir University (Surat) · Rai University (Ahmedabad) · Vidhyadeep University (Surat) · Madhav University (Sirohi) · SAM Global University (Bhopal) · Jagadguru Kripalu University (Cuttack) · NIILM University (Kaithal).",
        "",
        "*(Note on ultra-elite outliers: BITS Pilani, ranked #11 Engineering with ₹18–19L median salary, was also intentionally excluded from the CodingPro outreach list because legacy Tier-1 institutes build AI curricula and labs in-house rather than buying white-label campus enablement.)*",
        "",
        "---",
        "",
        "## 2. Scoring Methodology (6 Weighted Features = 100 Points)",
        "",
        "A naive list ranks universities by prestige alone. A **commercial AI-campus fit model** optimizes for **deal size (seat scale), accreditation motivation, AI/DS readiness, tuition margin headroom, and placement-ROI urgency**:",
        "",
        "| Feature | Weight | Scoring Rule (1–5) | Why It Matters to Reducate.ai / Planto.ai |",
        "|---|---:|---|---|",
        "| **Student / Enrollment Scale** | **25%** | `40k+=5`, `25–39k=4.2`, `15–24k=3.4`, `10–14k=2.6`, `<10k=1.8` | Higher seat volume lowers per-student CoE cost and drives larger annual campus contracts. |",
        "| **Accreditation (NAAC CGPA)** | **15%** | `≥3.65=5`, `3.51–3.64=4.5`, `3.35–3.50=4`, `3.25–3.34=3.5`, `≥3.0=3` | VCs of NAAC A+/A++ campuses budget proactively for AI Centres of Excellence to defend re-accreditation. |",
        "| **NIRF 2025 Momentum** | **15%** | Best of Eng/Univ rank: `≤30=5`, `31–60=4.4`, `61–100=3.8`, `101–150=3.2`, `151+=2.6` | Ranked private universities compete actively on research, virtual labs, and placements to climb bands. |",
        "| **AI / Data Science Depth** | **15%** | Verified dedicated B.Tech AI/DS/ML programs & campus focus (`1–5`) | Signals Dean/HoD readiness — faster cycle time than pitching AI from scratch. |",
        "| **Fee Capacity (4-yr B.Tech Midpoint)** | **15%** | `≥₹18L=5`, `₹14–17.9L=4.4`, `₹11–13.9L=3.8`, `₹8–10.9L=3`, `<₹8L=2.2` | Indicates student fee headroom to bundle CodingPro/virtual lab/CoE charges sustainably. |",
        "| **Placement Upside & CoE Fit** | **15%** | `₹5–8.5L=5`, `₹8.5–11L=4.2`, `₹4–4.9L=3.8`, `>₹11L=3.0` | Sweet spot where AI mock interviews, AI exams & hands-on coding labs produce **measurable median-salary lift** (above ₹11L, campuses buy PlantoOS research labs rather than placement prep). |",
        "",
        "Formula (implemented live in Excel):  ",
        "`Total Score (/100) = 20 × (0.25·Scale + 0.15·NAAC + 0.15·NIRF + 0.15·AI_Depth + 0.15·FeeCap + 0.15·UpskillFit)`",
        "",
        "---",
        "",
        "## 3. Full Ranked Table — 25 Net-New Private Universities",
        "",
        "| Rank | University | City, State | NIRF 2025 | NAAC (CGPA) | Est. Students | B.Tech 4-yr Fee Mid (₹L) | Median Salary (₹LPA) | Score (/100) | Recommended Product Fit |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['rank']} | **{r['name']}** | {r['city']}, {r['state']} | {r['nirf_eng_2025']} | "
            f"{r['naac_grade']} ({r['naac_cgpa']:.2f}) | {r['total_students']:,} | ₹{r['fee_mid_l']:.2f}L | "
            f"₹{r['median_lpa']:.2f}L | **{r['total_score']:.2f}** | {r['product_fit']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Why the Top 5 Rank at the Top",
        "",
    ]
    for r in top5:
        lines.append(f"### #{r['rank']} — {r['name']} ({r['total_score']:.2f} / 100)")
        lines.append(
            f"- **Verified Profile:** {r['city']}, {r['state']} · {r['type']} · est. {r['est_year']} · "
            f"NIRF 2025 **{r['nirf_eng_2025']}** · NAAC **{r['naac_grade']} ({r['naac_cgpa']:.2f})** · "
            f"~**{r['total_students']:,}** total students ({r['ug_eng_note']}) · Fee midpoint **₹{r['fee_mid_l']:.2f}L** · Median **₹{r['median_lpa']:.2f} LPA**."
        )
        lines.append(f"- **AI/DS Footprint:** {r['ai_ds_programs']}.")
        lines.append(f"- **Commercial Thesis ({r['product_fit']}):** {r['why_fit']}")
        lines.append("")

    lines += [
        "## 5. Actionable Go-To-Market Split (Bonus Insight)",
        "",
        "- **Wave 1 — High-Volume Dual-Fit Flagships (Scale + Placement Lift + On-Device Cost Savings):** SRMIST, VIT, LPU, Amrita, Amity Noida — lead with **\"Zero per-query AI lab costs at 10,000+ student scale\"** (PlantoOS + HP CoE) paired with AI mock interviews/exams (CodingPro).",
        "- **Wave 2 — Fast-Closing Regional Cluster Expansions:** **Parul University (Vadodara)** sits right next to CodingPro's existing Gujarat partners (JG, Rai, Bhagwan Mahavir, Vidhyadeep); **GLA University (Mathura)** shares a city with existing partner Sanskriti University; **KIIT / SOA (Bhubaneswar)** extend the Odisha cluster beside Jagadguru Kripalu University.",
        "- **Wave 3 — Premium PlantoOS Research Lighthouses:** **MAHE/MIT Manipal, Thapar, Symbiosis (SIT Pune), PES University** — lead strictly with **on-device data privacy, zero cloud token bills, and custom RAG/agentic research labs** rather than placement prep.",
        "",
        "## 6. Data Limitations & Transparency",
        "",
        "- Total student enrollment varies across reporting sources (NIRF single-campus UG 4-yr filings vs. multi-campus group totals). Notes column in both CSV and Excel explicitly labels scope for every row.",
        "- Some mid-tier universities report ranges rather than a single public NIRF salary figure (e.g., Parul ₹5.0–6.0L, Graphic Era ₹5.0–6.5L); midpoints are used transparently for deterministic scoring.",
        "- Visual charts saved alongside this report: `top15_university_scores.png` and `score_breakdown_top5.png`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    rows = compute_scores()
    csv_path = write_csv(rows)
    xlsx_path = write_excel(rows)
    write_charts(rows)
    md_path = write_markdown(rows)
    print(f"Wrote {csv_path.name}, {xlsx_path.name}, charts, and {md_path.name}")
    print("\nTOP 10:")
    for r in rows[:10]:
        print(f"  #{r['rank']:02d} {r['short']:22s} | score={r['total_score']:5.2f} | students={r['total_students']:>6,} | {r['product_fit']}")


if __name__ == "__main__":
    main()

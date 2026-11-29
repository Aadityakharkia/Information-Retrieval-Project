"""
backend/memory/lab_knowledge.py
Curated reference for common blood tests: what each test measures, the conditions a HIGH or LOW value is
commonly associated with, the medicines doctors commonly use for those conditions, and everyday advice.

This is general education, written from standard clinical references (WHO, NIH MedlinePlus, NICE / ICMR
guidance). It is NOT a diagnosis or a prescription: HealthNest shows it next to a value only when the value
lies outside the range printed on the patient's own report, and the page always says that only a doctor
can decide whether any medicine is needed. Doses are never shown.
"""

import re
from typing import Any, Dict, List, Optional, Set

# Order matters: more specific names first (HbA1c before Hemoglobin, MCHC before MCH, VLDL before LDL).
TESTS: List[Dict[str, Any]] = [
    # ---------------- Diabetes ----------------
    {"key": "hba1c", "name": "HbA1c", "panel": "Diabetes", "pattern": r"hba1c|\ba1c\b|glycated|glycosylated",
     "about": "Average blood sugar over the last 2-3 months.",
     "high": {"conditions": ["Prediabetes (5.7-6.4%)", "Diabetes (6.5% or more)"],
              "medicines": ["Metformin", "Glimepiride", "Sitagliptin", "Dapagliflozin", "Insulin"],
              "advice": ["Cut sugary drinks, sweets and refined flour", "Walk at least 30 minutes most days", "Re-test in 3 months"]},
     "low": {"conditions": ["Frequent low blood sugar", "Recent blood loss or anaemia can falsely lower HbA1c"],
             "medicines": [], "advice": ["Discuss low sugar episodes with your doctor"]}},
    {"key": "glucose_fasting", "name": "Fasting blood sugar", "panel": "Diabetes",
     "pattern": r"(fasting|\bfbs\b|\bfbg\b|\bfpg\b).*(glucose|sugar)|(glucose|sugar).*(fasting|\bf\b)|^fbs$|\bfbs\b",
     "about": "Blood sugar after 8-12 hours without food.",
     "high": {"conditions": ["Prediabetes (100-125 mg/dL)", "Diabetes (126 mg/dL or more)"],
              "medicines": ["Metformin", "Glimepiride", "Sitagliptin", "Insulin"],
              "advice": ["Limit rice, sweets and sugary drinks", "Regular exercise", "Confirm with HbA1c"]},
     "low": {"conditions": ["Hypoglycaemia (low blood sugar)"], "medicines": ["Glucose (oral, for an episode)"],
             "advice": ["Do not skip meals", "Tell your doctor if you take diabetes medicines"]}},
    {"key": "glucose_pp", "name": "Post-meal / random blood sugar", "panel": "Diabetes",
     "pattern": r"(post\s*prandial|\bpp\b|random|2\s*h).*(glucose|sugar)|(glucose|sugar).*(post|\bpp\b|random|2\s*h)|\bppbs\b|\brbs\b|\bppbg\b",
     "about": "Blood sugar after a meal or at a random time.",
     "high": {"conditions": ["Diabetes or impaired glucose tolerance"], "medicines": ["Metformin", "Glimepiride", "Voglibose", "Insulin"],
              "advice": ["Smaller, balanced meals", "A short walk after meals helps"]},
     "low": {"conditions": ["Hypoglycaemia"], "medicines": ["Glucose (oral, for an episode)"], "advice": ["Eat regular meals"]}},
    {"key": "glucose", "name": "Blood glucose", "panel": "Diabetes", "pattern": r"glucose|blood sugar|\bsugar\b",
     "about": "Amount of sugar in the blood.",
     "high": {"conditions": ["High blood sugar (hyperglycaemia)", "Diabetes"], "medicines": ["Metformin", "Glimepiride", "Insulin"],
              "advice": ["Confirm with a fasting test and HbA1c"]},
     "low": {"conditions": ["Hypoglycaemia"], "medicines": ["Glucose (oral, for an episode)"], "advice": ["Eat regular meals"]}},

    # ---------------- Lipids ----------------
    {"key": "vldl", "name": "VLDL cholesterol", "panel": "Lipid profile", "pattern": r"\bvldl\b|very low density",
     "about": "A carrier of triglycerides in the blood.",
     "high": {"conditions": ["High triglycerides", "Raised heart disease risk"], "medicines": ["Atorvastatin", "Fenofibrate", "Omega-3 fatty acids"],
              "advice": ["Reduce sugar, alcohol and fried food"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "non_hdl", "name": "Non-HDL cholesterol", "panel": "Lipid profile", "pattern": r"non[\s-]*hdl",
     "about": "All the 'bad' cholesterol (total minus HDL).",
     "high": {"conditions": ["Raised heart disease risk"], "medicines": ["Atorvastatin", "Rosuvastatin"], "advice": ["Heart-healthy diet and exercise"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "ldl", "name": "LDL cholesterol", "panel": "Lipid profile", "pattern": r"\bldl\b|low density",
     "about": "'Bad' cholesterol that builds up in arteries.",
     "high": {"conditions": ["High LDL cholesterol (hyperlipidaemia)", "Raised risk of heart attack and stroke"],
              "medicines": ["Atorvastatin", "Rosuvastatin", "Ezetimibe"],
              "advice": ["Less fried food, ghee, butter and red meat", "More fibre: oats, dal, vegetables", "Exercise 150 minutes a week"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "hdl", "name": "HDL cholesterol", "panel": "Lipid profile", "pattern": r"\bhdl\b|high density",
     "about": "'Good' cholesterol that removes cholesterol from arteries.",
     "high": {"conditions": ["Usually protective"], "medicines": [], "advice": []},
     "low": {"conditions": ["Low HDL: raised heart disease risk", "Often with diabetes, smoking or inactivity"],
             "medicines": ["Treatment targets LDL and lifestyle (e.g. Atorvastatin)"],
             "advice": ["Regular exercise raises HDL", "Stop smoking", "Lose extra weight"]}},
    {"key": "triglycerides", "name": "Triglycerides", "panel": "Lipid profile", "pattern": r"triglycer|\btg\b|\btgl\b",
     "about": "Fats in the blood that come from food, sugar and alcohol.",
     "high": {"conditions": ["Hypertriglyceridaemia", "Raised heart and pancreatitis risk", "Often with diabetes or fatty liver"],
              "medicines": ["Fenofibrate", "Omega-3 fatty acids", "Atorvastatin"],
              "advice": ["Cut sugar, sweets and alcohol", "Fast properly (10-12 h) before re-testing"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "cholesterol", "name": "Total cholesterol", "panel": "Lipid profile", "pattern": r"cholesterol",
     "about": "All the cholesterol in your blood.",
     "high": {"conditions": ["High cholesterol (hypercholesterolaemia)", "Raised heart disease risk"],
              "medicines": ["Atorvastatin", "Rosuvastatin"], "advice": ["Heart-healthy diet and exercise", "Check LDL and HDL"]},
     "low": {"conditions": ["Rarely: malnutrition, overactive thyroid or liver disease"], "medicines": [], "advice": []}},

    # ---------------- Blood count ----------------
    {"key": "mchc", "name": "MCHC", "panel": "Blood count", "pattern": r"\bmchc\b|corpuscular h(a)?emoglobin conc",
     "about": "How concentrated haemoglobin is inside red cells.",
     "high": {"conditions": ["Hereditary spherocytosis", "Sample or lab artefact"], "medicines": [], "advice": ["Usually re-checked with a smear"]},
     "low": {"conditions": ["Iron deficiency anaemia"], "medicines": ["Ferrous sulfate / ferrous ascorbate (iron)", "Folic acid"],
             "advice": ["Iron-rich food: green leafy vegetables, jaggery, dates, meat"]}},
    {"key": "mch", "name": "MCH", "panel": "Blood count", "pattern": r"\bmch\b|corpuscular h(a)?emoglobin(?!\s*conc)",
     "about": "Average haemoglobin in one red cell.",
     "high": {"conditions": ["Vitamin B12 or folate deficiency"], "medicines": ["Vitamin B12 (methylcobalamin)", "Folic acid"], "advice": []},
     "low": {"conditions": ["Iron deficiency anaemia", "Thalassaemia trait"], "medicines": ["Iron supplements"], "advice": []}},
    {"key": "mcv", "name": "MCV", "panel": "Blood count", "pattern": r"\bmcv\b|corpuscular volume",
     "about": "Average size of red blood cells.",
     "high": {"conditions": ["Vitamin B12 or folate deficiency (macrocytic anaemia)", "Alcohol use", "Hypothyroidism"],
              "medicines": ["Vitamin B12 (methylcobalamin)", "Folic acid"], "advice": []},
     "low": {"conditions": ["Iron deficiency anaemia (microcytic)", "Thalassaemia trait"], "medicines": ["Iron supplements"], "advice": []}},
    {"key": "rdw", "name": "RDW", "panel": "Blood count", "pattern": r"\brdw\b|distribution width",
     "about": "How much red cells vary in size.",
     "high": {"conditions": ["Mixed or early nutritional anaemia (iron, B12, folate)"], "medicines": ["Iron / B12 / folic acid as advised"], "advice": []},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "hematocrit", "name": "Haematocrit (PCV)", "panel": "Blood count", "pattern": r"h(a)?ematocrit|\bpcv\b|\bhct\b|packed cell",
     "about": "Share of blood volume made of red cells.",
     "high": {"conditions": ["Dehydration", "Polycythaemia", "Smoking or high altitude"], "medicines": [], "advice": ["Drink enough water and re-test"]},
     "low": {"conditions": ["Anaemia"], "medicines": ["Iron supplements", "Folic acid"], "advice": []}},
    {"key": "hemoglobin", "name": "Haemoglobin", "panel": "Blood count", "pattern": r"h(a)?emoglobin|\bhb\b|\bhgb\b",
     "about": "The protein in red cells that carries oxygen.",
     "high": {"conditions": ["Dehydration", "Polycythaemia", "Smoking, lung disease or high altitude"], "medicines": [],
              "advice": ["Drink enough water and re-test", "Tell your doctor if you smoke"]},
     "low": {"conditions": ["Anaemia (iron, vitamin B12 or folate deficiency)", "Blood loss (e.g. heavy periods, piles, ulcers)"],
             "medicines": ["Ferrous sulfate / ferrous ascorbate (iron)", "Folic acid", "Vitamin B12 (methylcobalamin)"],
             "advice": ["Iron-rich food: spinach, beetroot, jaggery, dates, pulses, eggs, meat", "Vitamin C (lemon, amla) with meals helps iron absorption",
                        "Avoid tea or coffee right after meals"]}},
    {"key": "rbc", "name": "RBC count", "panel": "Blood count", "pattern": r"\brbc\b|red (blood )?cell|erythrocyte",
     "about": "Number of red blood cells.",
     "high": {"conditions": ["Dehydration", "Polycythaemia", "Thalassaemia trait (with low MCV)"], "medicines": [], "advice": []},
     "low": {"conditions": ["Anaemia"], "medicines": ["Iron supplements", "Folic acid", "Vitamin B12"], "advice": []}},
    {"key": "platelets", "name": "Platelet count", "panel": "Blood count", "pattern": r"platelet|\bplt\b|thrombocyte",
     "about": "Cells that help blood clot.",
     "high": {"conditions": ["Reactive thrombocytosis (infection, inflammation, iron deficiency)", "Rarely a bone-marrow disorder"],
              "medicines": [], "advice": ["Usually re-checked after the infection settles"]},
     "low": {"conditions": ["Thrombocytopenia: viral fever such as dengue, medicines, ITP"], "medicines": ["Paracetamol for fever (avoid aspirin and ibuprofen)"],
             "advice": ["Seek care for bleeding gums, black stools or rash spots", "Drink plenty of fluids"]}},
    {"key": "neutrophils", "name": "Neutrophils", "panel": "Blood count", "pattern": r"neutrophil|polymorph|\bpmn\b",
     "about": "White cells that fight bacteria.",
     "high": {"conditions": ["Bacterial infection", "Stress or steroid medicines"], "medicines": ["Antibiotics only if a doctor finds a bacterial infection"], "advice": []},
     "low": {"conditions": ["Viral infection", "Some medicines", "Vitamin B12 deficiency"], "medicines": [], "advice": ["Avoid sick contacts until re-tested"]}},
    {"key": "lymphocytes", "name": "Lymphocytes", "panel": "Blood count", "pattern": r"lymphocyte",
     "about": "White cells that fight viruses.",
     "high": {"conditions": ["Viral infection", "Recovery phase of infection"], "medicines": [], "advice": []},
     "low": {"conditions": ["Acute stress or infection", "Steroid use"], "medicines": [], "advice": []}},
    {"key": "eosinophils", "name": "Eosinophils", "panel": "Blood count", "pattern": r"eosinophil|\baec\b",
     "about": "White cells involved in allergy and worm infections.",
     "high": {"conditions": ["Allergy, asthma or eczema", "Intestinal worms"], "medicines": ["Albendazole (for worms)", "Cetirizine / levocetirizine (for allergy)"],
              "advice": []},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "monocytes", "name": "Monocytes", "panel": "Blood count", "pattern": r"monocyte",
     "about": "White cells that clean up infection.",
     "high": {"conditions": ["Chronic infection or inflammation"], "medicines": [], "advice": []},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "wbc", "name": "WBC count", "panel": "Blood count", "pattern": r"\bwbc\b|\btlc\b|white (blood )?cell|leu(c|k)ocyte",
     "about": "Total white blood cells that fight infection.",
     "high": {"conditions": ["Infection", "Inflammation", "Stress or steroid medicines"], "medicines": ["Treatment depends on the cause (antibiotics only for bacterial infection)"],
              "advice": []},
     "low": {"conditions": ["Viral infection", "Some medicines", "Vitamin B12 / folate deficiency"], "medicines": [], "advice": []}},
    {"key": "esr", "name": "ESR", "panel": "Inflammation", "pattern": r"\besr\b|sedimentation",
     "about": "A general marker of inflammation.",
     "high": {"conditions": ["Infection (including TB)", "Inflammatory or autoimmune disease", "Anaemia and pregnancy also raise ESR"],
              "medicines": [], "advice": ["Your doctor will look for the cause"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "crp", "name": "CRP", "panel": "Inflammation", "pattern": r"\bcrp\b|c[\s-]*reactive",
     "about": "A protein that rises quickly with inflammation or infection.",
     "high": {"conditions": ["Infection", "Inflammation", "Raised heart risk (hs-CRP)"], "medicines": [], "advice": ["Your doctor will look for the cause"]},
     "low": {"conditions": ["Normal"], "medicines": [], "advice": []}},

    # ---------------- Kidney ----------------
    {"key": "egfr", "name": "eGFR", "panel": "Kidney", "pattern": r"\begfr\b|\bgfr\b|filtration rate",
     "about": "How well the kidneys filter blood.",
     "high": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []},
     "low": {"conditions": ["Chronic kidney disease (if low for 3 months or more)"], "medicines": ["Telmisartan / losartan (kidney protection)", "Dapagliflozin"],
             "advice": ["Control blood pressure and sugar", "Avoid painkillers like ibuprofen and diclofenac", "See a nephrologist"]}},
    {"key": "creatinine", "name": "Creatinine", "panel": "Kidney", "pattern": r"creatinine",
     "about": "A waste product cleared by the kidneys.",
     "high": {"conditions": ["Reduced kidney function", "Dehydration", "High protein intake or creatine supplements"],
              "medicines": ["Treatment depends on the cause; telmisartan / losartan protect kidneys in diabetes or high BP"],
              "advice": ["Drink enough water", "Avoid painkillers like ibuprofen and diclofenac"]},
     "low": {"conditions": ["Low muscle mass", "Pregnancy"], "medicines": [], "advice": []}},
    {"key": "urea", "name": "Urea / BUN", "panel": "Kidney", "pattern": r"\burea\b|\bbun\b|urea nitrogen",
     "about": "A waste product from protein, cleared by the kidneys.",
     "high": {"conditions": ["Dehydration", "Reduced kidney function", "High protein diet"], "medicines": [], "advice": ["Drink enough water and re-test"]},
     "low": {"conditions": ["Low protein intake", "Liver disease"], "medicines": [], "advice": []}},
    {"key": "uric_acid", "name": "Uric acid", "panel": "Kidney", "pattern": r"uric",
     "about": "A waste product from purines in food.",
     "high": {"conditions": ["Hyperuricaemia", "Gout", "Kidney stones"], "medicines": ["Febuxostat", "Allopurinol", "Colchicine (for a gout attack)"],
              "advice": ["Less red meat, organ meat, seafood and alcohol", "Drink plenty of water"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},

    # ---------------- Liver ----------------
    {"key": "alt", "name": "SGPT / ALT", "panel": "Liver", "pattern": r"sgpt|\balt\b|alanine",
     "about": "A liver enzyme; rises when liver cells are irritated.",
     "high": {"conditions": ["Fatty liver", "Hepatitis (viral, alcohol, medicines)"], "medicines": ["Ursodeoxycholic acid (if advised)", "Vitamin E (in some fatty liver cases)"],
              "advice": ["Avoid alcohol", "Lose extra weight", "Check hepatitis B and C"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "ast", "name": "SGOT / AST", "panel": "Liver", "pattern": r"sgot|\bast\b|aspartate",
     "about": "An enzyme in liver and muscle.",
     "high": {"conditions": ["Liver injury (fatty liver, alcohol, hepatitis)", "Muscle injury or hard exercise"], "medicines": [], "advice": ["Avoid alcohol"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "alp", "name": "Alkaline phosphatase", "panel": "Liver", "pattern": r"alkaline phosphatase|\balp\b",
     "about": "An enzyme from liver, bile ducts and bone.",
     "high": {"conditions": ["Bile duct blockage or gallstones", "Bone growth or bone disease", "Vitamin D deficiency"], "medicines": [], "advice": []},
     "low": {"conditions": ["Zinc or magnesium deficiency (rare)"], "medicines": [], "advice": []}},
    {"key": "ggt", "name": "GGT", "panel": "Liver", "pattern": r"\bggt\b|gamma\s*g",
     "about": "A liver enzyme sensitive to alcohol and bile flow.",
     "high": {"conditions": ["Alcohol use", "Fatty liver", "Bile duct problems"], "medicines": [], "advice": ["Avoid alcohol"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "bilirubin", "name": "Bilirubin", "panel": "Liver", "pattern": r"bilirubin",
     "about": "A yellow pigment cleared by the liver.",
     "high": {"conditions": ["Jaundice: hepatitis, gallstones, or red cell breakdown", "Gilbert syndrome (harmless)"],
              "medicines": ["Treatment depends on the cause"], "advice": ["See a doctor if eyes or urine turn yellow"]},
     "low": {"conditions": ["Usually not a concern"], "medicines": [], "advice": []}},
    {"key": "albumin", "name": "Albumin", "panel": "Liver", "pattern": r"albumin(?!.*globulin ratio)",
     "about": "The main blood protein, made by the liver.",
     "high": {"conditions": ["Dehydration"], "medicines": [], "advice": ["Drink enough water"]},
     "low": {"conditions": ["Malnutrition", "Liver disease", "Kidney protein loss"], "medicines": [], "advice": ["Protein-rich diet: dal, eggs, paneer, fish"]}},
    {"key": "protein", "name": "Total protein", "panel": "Liver", "pattern": r"total protein|\bprotein\b",
     "about": "All proteins in the blood.",
     "high": {"conditions": ["Dehydration", "Chronic inflammation"], "medicines": [], "advice": []},
     "low": {"conditions": ["Malnutrition", "Liver or kidney disease"], "medicines": [], "advice": ["Protein-rich diet"]}},

    # ---------------- Thyroid ----------------
    {"key": "tsh", "name": "TSH", "panel": "Thyroid", "pattern": r"\btsh\b|thyroid stimulating",
     "about": "Pituitary hormone that controls the thyroid.",
     "high": {"conditions": ["Hypothyroidism (underactive thyroid)"], "medicines": ["Levothyroxine (thyroxine)"],
              "advice": ["Take thyroxine on an empty stomach if prescribed", "Re-test in 6-8 weeks after any dose change"]},
     "low": {"conditions": ["Hyperthyroidism (overactive thyroid)", "Too high a thyroxine dose"], "medicines": ["Carbimazole", "Methimazole", "Propranolol (for symptoms)"],
             "advice": []}},
    {"key": "t3", "name": "T3", "panel": "Thyroid", "pattern": r"\b(f|free\s*|total\s*)?t3\b|triiodothyronine",
     "about": "Active thyroid hormone.",
     "high": {"conditions": ["Hyperthyroidism"], "medicines": ["Carbimazole", "Methimazole"], "advice": []},
     "low": {"conditions": ["Hypothyroidism", "Long illness"], "medicines": ["Levothyroxine"], "advice": []}},
    {"key": "t4", "name": "T4", "panel": "Thyroid", "pattern": r"\b(f|free\s*|total\s*)?t4\b|thyroxine",
     "about": "Main thyroid hormone.",
     "high": {"conditions": ["Hyperthyroidism"], "medicines": ["Carbimazole", "Methimazole"], "advice": []},
     "low": {"conditions": ["Hypothyroidism"], "medicines": ["Levothyroxine"], "advice": []}},

    # ---------------- Vitamins, iron and minerals ----------------
    {"key": "vitamin_d", "name": "Vitamin D", "panel": "Vitamins & minerals", "pattern": r"vitamin\s*d|25[\s-]*oh|calciferol",
     "about": "Needed for strong bones, muscles and immunity.",
     "high": {"conditions": ["Too many supplements (toxicity)"], "medicines": [], "advice": ["Stop extra vitamin D until you see your doctor"]},
     "low": {"conditions": ["Vitamin D deficiency", "Bone pain, weakness, osteoporosis risk"], "medicines": ["Cholecalciferol (vitamin D3)", "Calcium + vitamin D3"],
             "advice": ["15-20 minutes of sunlight on arms and face", "Milk, eggs, fish"]}},
    {"key": "vitamin_b12", "name": "Vitamin B12", "panel": "Vitamins & minerals", "pattern": r"b\s*12|cobalamin",
     "about": "Needed for nerves and red blood cells.",
     "high": {"conditions": ["Supplements; rarely liver disease"], "medicines": [], "advice": []},
     "low": {"conditions": ["B12 deficiency (common in vegetarians and with metformin)", "Anaemia, tingling, tiredness"],
             "medicines": ["Methylcobalamin (oral or injection)"], "advice": ["Milk, curd, paneer, eggs, fish"]}},
    {"key": "folate", "name": "Folate", "panel": "Vitamins & minerals", "pattern": r"folate|folic",
     "about": "A B vitamin needed for new cells.",
     "high": {"conditions": ["Supplements"], "medicines": [], "advice": []},
     "low": {"conditions": ["Folate deficiency anaemia"], "medicines": ["Folic acid"], "advice": ["Green leafy vegetables, pulses"]}},
    {"key": "ferritin", "name": "Ferritin", "panel": "Vitamins & minerals", "pattern": r"ferritin",
     "about": "The body's iron store.",
     "high": {"conditions": ["Inflammation or infection", "Iron overload", "Fatty liver"], "medicines": [], "advice": []},
     "low": {"conditions": ["Iron deficiency (even before anaemia)"], "medicines": ["Ferrous sulfate / ferrous ascorbate (iron)"], "advice": ["Iron-rich food with vitamin C"]}},
    {"key": "iron", "name": "Serum iron", "panel": "Vitamins & minerals", "pattern": r"\biron\b(?!.*binding)",
     "about": "Iron circulating in the blood.",
     "high": {"conditions": ["Iron overload", "Too many supplements"], "medicines": [], "advice": []},
     "low": {"conditions": ["Iron deficiency"], "medicines": ["Ferrous sulfate / ferrous ascorbate (iron)"], "advice": ["Iron-rich food with vitamin C"]}},
    {"key": "calcium", "name": "Calcium", "panel": "Vitamins & minerals", "pattern": r"calcium",
     "about": "Mineral for bones, nerves and muscles.",
     "high": {"conditions": ["Overactive parathyroid", "Too many supplements"], "medicines": [], "advice": []},
     "low": {"conditions": ["Vitamin D deficiency", "Low albumin"], "medicines": ["Calcium + vitamin D3"], "advice": ["Milk, curd, ragi, sesame"]}},
    {"key": "magnesium", "name": "Magnesium", "panel": "Electrolytes", "pattern": r"magnesium",
     "about": "Mineral for muscles, nerves and heart rhythm.",
     "high": {"conditions": ["Kidney problems", "Antacid or supplement use"], "medicines": [], "advice": []},
     "low": {"conditions": ["Diarrhoea, alcohol, some medicines"], "medicines": ["Magnesium supplements"], "advice": []}},
    {"key": "sodium", "name": "Sodium", "panel": "Electrolytes", "pattern": r"sodium|\bna\b",
     "about": "Salt balance in the body.",
     "high": {"conditions": ["Dehydration"], "medicines": [], "advice": ["Drink water; see a doctor if confused or very thirsty"]},
     "low": {"conditions": ["Hyponatraemia: vomiting, diarrhoea, water pills, some medicines"], "medicines": [], "advice": ["See a doctor, especially if dizzy or confused"]}},
    {"key": "potassium", "name": "Potassium", "panel": "Electrolytes", "pattern": r"potassium|\bk\b",
     "about": "Mineral that controls heart and muscle function.",
     "high": {"conditions": ["Kidney problems", "Some BP medicines", "Haemolysed sample"], "medicines": [], "advice": ["Needs prompt medical review"]},
     "low": {"conditions": ["Vomiting, diarrhoea, water pills"], "medicines": ["Potassium chloride (if advised)"], "advice": ["Banana, coconut water, oranges"]}},
    {"key": "chloride", "name": "Chloride", "panel": "Electrolytes", "pattern": r"chloride|\bcl\b",
     "about": "Works with sodium to keep fluid balance.",
     "high": {"conditions": ["Dehydration"], "medicines": [], "advice": []},
     "low": {"conditions": ["Vomiting"], "medicines": [], "advice": []}},
    {"key": "psa", "name": "PSA", "panel": "Other", "pattern": r"\bpsa\b|prostate specific",
     "about": "A protein from the prostate gland.",
     "high": {"conditions": ["Enlarged prostate (BPH)", "Prostate infection", "Needs checking for prostate cancer"], "medicines": ["Tamsulosin (for BPH symptoms)"],
              "advice": ["See a urologist"]},
     "low": {"conditions": ["Normal"], "medicines": [], "advice": []}},
]
_COMPILED = [(t, re.compile(t["pattern"], re.I)) for t in TESTS]
BY_KEY = {t["key"]: t for t in TESTS}
PANEL_ORDER = ["Blood count", "Diabetes", "Lipid profile", "Kidney", "Liver", "Thyroid", "Vitamins & minerals", "Electrolytes", "Inflammation", "Other"]


def lookup(test_name: str) -> Optional[Dict[str, Any]]:
    """Reference entry for a test name as printed on a report ('Haemoglobin (Hb)' -> hemoglobin)."""
    name = re.sub(r"\s+", " ", test_name.lower()).strip()
    for t, rx in _COMPILED:
        if rx.search(name):
            return t
    return None


def guidance(entry: Optional[Dict[str, Any]], status: Optional[str]) -> Optional[Dict[str, Any]]:
    if not entry or status not in ("above", "below"):
        return None
    g = entry["high" if status == "above" else "low"]
    return {"conditions": list(g["conditions"]), "medicines": list(g["medicines"]), "advice": list(g["advice"])}


# Disease / everyday words in a question -> tests that speak to it ("anaemia" -> haemoglobin, MCV ...)
_QUESTION_TOPICS = {
    r"an(a)?emi|khoon ki kami|weak(ness)?|tired|fatigue|thakan": {"hemoglobin", "rbc", "mcv", "mch", "mchc", "ferritin", "iron", "vitamin_b12", "folate"},
    r"diabet|sugar|madhumeh|शुगर": {"hba1c", "glucose_fasting", "glucose_pp", "glucose"},
    r"heart|cardiac|cholesterol|lipid|stroke|dil": {"ldl", "hdl", "triglycerides", "cholesterol", "vldl"},
    r"thyroid|थायराइड|weight gain|hair fall": {"tsh", "t3", "t4"},
    r"kidney|gurda|renal": {"creatinine", "urea", "egfr", "uric_acid"},
    r"gout|joint pain|uric": {"uric_acid"},
    r"liver|jaundice|fatty|piliya|hepat": {"alt", "ast", "alp", "ggt", "bilirubin", "albumin"},
    r"dengue|platelet|bleed": {"platelets"},
    r"infection|fever|bukhar|bukhaar": {"wbc", "neutrophils", "lymphocytes", "crp", "esr"},
    r"bone|vitamin d|sunlight|osteo": {"vitamin_d", "calcium"},
    r"\bb12\b|numb|tingling|vegetarian": {"vitamin_b12"},
    r"allerg|asthma|worm": {"eosinophils"},
}
_QUESTION_RX = [(re.compile(p, re.I), keys) for p, keys in _QUESTION_TOPICS.items()]


def keys_for_question(question: str) -> Set[str]:
    out: Set[str] = set()
    for rx, keys in _QUESTION_RX:
        if rx.search(question):
            out |= keys
    return out

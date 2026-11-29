"""
Downloads official FDA drug labels (openFDA, public domain) for common medicine ingredients and stores the
patient-relevant sections locally, so medicine questions never send anything to an outside service.
Run:  .venv/bin/python -m backend.drugs.build_labels      (about 2 minutes; ~150 requests, no API key needed)
Writes data/processed/drugs/fda_labels.json (git-ignored; rebuild any time).

Dosage sections are deliberately NOT kept: US doses can differ from Indian prescriptions, and HealthNest must
never suggest a dose other than the one the doctor wrote.
"""
import json
import re
import time
from pathlib import Path

import requests

import config

OUT = config.PROCESSED_DATA_DIR / "drugs" / "fda_labels.json"
API = "https://api.fda.gov/drug/label.json"
SECTIONS = ["boxed_warning", "purpose", "indications_and_usage", "contraindications", "do_not_use", "warnings_and_cautions",
            "warnings", "ask_doctor", "stop_use", "when_using", "adverse_reactions", "drug_interactions", "pregnancy",
            "pregnancy_or_breast_feeding", "information_for_patients"]
MAX_SECTION_CHARS = 2500

# Ingredient name as used by HealthNest -> name in US labels. Grouped by use; common in Indian prescriptions.
INGREDIENTS = {
    # pain / fever / inflammation
    "paracetamol": "acetaminophen", "ibuprofen": "ibuprofen", "diclofenac": "diclofenac", "naproxen": "naproxen", "aspirin": "aspirin",
    "mefenamic acid": "mefenamic acid", "celecoxib": "celecoxib", "etoricoxib": None, "aceclofenac": None, "nimesulide": None,
    "tramadol": "tramadol", "serratiopeptidase": None, "trypsin chymotrypsin": None,
    # antibiotics / anti-infectives
    "amoxicillin": "amoxicillin", "azithromycin": "azithromycin", "cefixime": "cefixime", "cefuroxime": "cefuroxime",
    "cefpodoxime": "cefpodoxime", "cephalexin": "cephalexin", "ciprofloxacin": "ciprofloxacin", "ofloxacin": "ofloxacin",
    "levofloxacin": "levofloxacin", "doxycycline": "doxycycline", "metronidazole": "metronidazole", "tinidazole": "tinidazole",
    "nitrofurantoin": "nitrofurantoin", "linezolid": "linezolid", "clindamycin": "clindamycin", "fluconazole": "fluconazole",
    "itraconazole": "itraconazole", "terbinafine": "terbinafine", "acyclovir": "acyclovir", "valacyclovir": "valacyclovir",
    "oseltamivir": "oseltamivir", "ivermectin": "ivermectin", "albendazole": "albendazole", "rifaximin": "rifaximin",
    "hydroxychloroquine": "hydroxychloroquine", "mupirocin": "mupirocin", "clotrimazole": "clotrimazole", "ketoconazole": "ketoconazole",
    "permethrin": "permethrin",
    # stomach / gut
    "pantoprazole": "pantoprazole", "omeprazole": "omeprazole", "esomeprazole": "esomeprazole", "rabeprazole": "rabeprazole",
    "famotidine": "famotidine", "ondansetron": "ondansetron", "metoclopramide": "metoclopramide", "domperidone": None,
    "loperamide": "loperamide", "dicyclomine": "dicyclomine", "simethicone": "simethicone", "lactulose": "lactulose",
    "bisacodyl": "bisacodyl", "sucralfate": "sucralfate", "ursodeoxycholic acid": "ursodiol", "racecadotril": None,
    "lactobacillus": None, "probiotic": None,
    # allergy / cough / respiratory
    "cetirizine": "cetirizine", "levocetirizine": "levocetirizine", "fexofenadine": "fexofenadine", "loratadine": "loratadine",
    "desloratadine": "desloratadine", "montelukast": "montelukast", "chlorpheniramine": "chlorpheniramine",
    "diphenhydramine": "diphenhydramine", "phenylephrine": "phenylephrine", "pseudoephedrine": "pseudoephedrine",
    "dextromethorphan": "dextromethorphan", "guaifenesin": "guaifenesin", "ambroxol": None, "salbutamol": "albuterol",
    "budesonide": "budesonide", "fluticasone": "fluticasone", "formoterol": "formoterol",
    # steroids
    "prednisolone": "prednisolone", "prednisone": "prednisone", "methylprednisolone": "methylprednisolone",
    "dexamethasone": "dexamethasone", "hydrocortisone": "hydrocortisone", "deflazacort": "deflazacort",
    # diabetes / thyroid
    "metformin": "metformin", "glimepiride": "glimepiride", "gliclazide": None, "sitagliptin": "sitagliptin", "vildagliptin": None,
    "dapagliflozin": "dapagliflozin", "empagliflozin": "empagliflozin", "pioglitazone": "pioglitazone", "levothyroxine": "levothyroxine",
    # heart / blood pressure / blood
    "amlodipine": "amlodipine", "telmisartan": "telmisartan", "losartan": "losartan", "olmesartan": "olmesartan", "ramipril": "ramipril",
    "enalapril": "enalapril", "metoprolol": "metoprolol", "atenolol": "atenolol", "bisoprolol": "bisoprolol", "propranolol": "propranolol",
    "hydrochlorothiazide": "hydrochlorothiazide", "chlorthalidone": "chlorthalidone", "furosemide": "furosemide", "torsemide": "torsemide",
    "spironolactone": "spironolactone", "atorvastatin": "atorvastatin", "rosuvastatin": "rosuvastatin", "clopidogrel": "clopidogrel",
    "warfarin": "warfarin", "apixaban": "apixaban", "rivaroxaban": "rivaroxaban", "nitroglycerin": "nitroglycerin",
    # brain / nerves / mood
    "alprazolam": "alprazolam", "clonazepam": "clonazepam", "escitalopram": "escitalopram", "sertraline": "sertraline",
    "fluoxetine": "fluoxetine", "amitriptyline": "amitriptyline", "gabapentin": "gabapentin", "pregabalin": "pregabalin",
    "sumatriptan": "sumatriptan", "levetiracetam": "levetiracetam", "methylcobalamin": None,
    # others
    "allopurinol": "allopurinol", "febuxostat": "febuxostat", "colchicine": "colchicine", "tamsulosin": "tamsulosin",
    "finasteride": "finasteride", "methotrexate": "methotrexate", "folic acid": "folic acid", "cholecalciferol": None,
    "calcium carbonate": "calcium carbonate", "ferrous sulfate": "ferrous sulfate", "misoprostol": "misoprostol",
    "progesterone": "progesterone", "isotretinoin": "isotretinoin", "minoxidil": "minoxidil", "tranexamic acid": "tranexamic acid",
}
# Fixed combinations with their own US label (looked up as one product).
COMBINATIONS = {("amoxicillin", "clavulanic acid"): "amoxicillin and clavulanate potassium"}


def fetch(us_name):
    for field in ("openfda.generic_name", "openfda.substance_name"):
        r = requests.get(API, params={"search": f'{field}:"{us_name}"', "limit": 25}, timeout=20)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        cands = []
        for lab in r.json().get("results", []):
            gen = " ".join(lab.get("openfda", {}).get("generic_name", [])).lower()
            single = (" and " not in gen and "," not in gen) or " and " in us_name
            if not lab.get("indications_and_usage") or not single or us_name.split()[0] not in gen:
                continue
            rx = "PRESCRIPTION" in " ".join(lab.get("openfda", {}).get("product_type", []))
            n_sections = sum(1 for s in SECTIONS if lab.get(s))
            cands.append((n_sections, rx, lab.get("effective_time", ""), lab))
        if cands:
            return max(cands, key=lambda c: c[:3])[3]
    return None


def clean(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_SECTION_CHARS].rsplit(". ", 1)[0] + "." if len(text) > MAX_SECTION_CHARS else text


if __name__ == "__main__":
    out = {"source": "openFDA drug labels (public domain)", "disclaimer": "", "downloaded": time.strftime("%Y-%m-%d"),
           "labels": {}, "no_us_label": sorted(k for k, v in INGREDIENTS.items() if v is None), "not_found": []}
    targets = [((k,), v) for k, v in INGREDIENTS.items() if v] + [(k, v) for k, v in COMBINATIONS.items()]
    for i, (key, us_name) in enumerate(targets, 1):
        try:
            lab = fetch(us_name)
        except requests.RequestException as exc:
            print("  network error", us_name, type(exc).__name__); lab = None
        name = " + ".join(key)
        if lab is None:
            out["not_found"].append(name); print(f"[{i}/{len(targets)}] {name}: NOT FOUND"); continue
        sections = {s: clean(" ".join(lab[s])) for s in SECTIONS if lab.get(s)}
        out["labels"][name] = {"ingredients": list(key), "us_name": us_name, "set_id": lab.get("set_id"), "effective_time": lab.get("effective_time"),
                               "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={lab.get('set_id')}",
                               "generic_name": lab.get("openfda", {}).get("generic_name", [""])[0], "sections": sections}
        print(f"[{i}/{len(targets)}] {name}: {len(sections)} sections", flush=True)
        time.sleep(0.3)  # stay well under openFDA's 240 requests/minute
    out["disclaimer"] = "Do not rely on openFDA to make decisions regarding medical care."
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("saved", OUT, "| labels", len(out["labels"]), "| not found", out["not_found"])

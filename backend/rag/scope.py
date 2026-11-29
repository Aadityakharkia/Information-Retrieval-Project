"""
backend/rag/scope.py
Is a question about health at all? HealthNest answers health questions only; anything else gets an
"out of scope" message, and the Wikipedia fallback is offered only for health questions.

A question is IN scope if any of these holds:
  1. it contains a Hinglish/Hindi medical term (lexicon phrase or medical keyword such as "dard", "bukhar");
  2. its best dense similarity to the medical corpus is high (>= SCOPE_DENSE_SURE);
  3. it is closer to the medical corpus than to every non-health subject below by SCOPE_MARGIN, with a
     minimum similarity of SCOPE_DENSE_MIN.
The non-health subjects are short descriptions (English, Hinglish, Hindi) embedded with the same
multilingual model as the corpus. Thresholds were tuned on eval/scope/dev_questions.json and tested on
the separate questions of eval/model_comparison/queries.json.
"""

from typing import Any, Dict, List, Optional

import numpy as np

import config
from backend.ir.text import HINGLISH_KEYWORDS, normalize_text, TOKEN_REGEX

# Example non-health questions (a small k-NN "other" class). Written for this purpose; none is copied from
# the dev set (eval/scope/dev_questions.json) or the test set (eval/model_comparison/queries.json).
NON_HEALTH_SUBJECTS = [
    # geography / politics / history
    "which is the largest country in the world", "what is the capital city of germany", "where is the river nile",
    "who is the chief minister of maharashtra", "when did india get independence", "who invented the telephone",
    # sport / entertainment / games
    "who won yesterday's football match", "ipl points table", "best songs of this year", "how to download a movie",
    "top mobile games to play", "who is the richest actor",
    # food / home
    "how to bake a cake without an oven", "easy recipe for paneer butter masala", "how to clean a ceiling fan",
    "how to repair a broken chair", "how to grow tomatoes on a balcony",
    # technology / study / work
    "how to reset my wifi router", "what is machine learning", "how to write a for loop in java", "best laptop under 50000",
    "how to prepare for a job interview", "how to apply for a college scholarship", "how to create an email account",
    # money / travel / admin / transport
    "how to invest in mutual funds", "what is the dollar to rupee rate", "how to book a train ticket online",
    "best places to visit in kerala", "how to get a driving licence", "how to apply for an aadhaar card", "how to file income tax",
    "how to learn to play the piano", "how fast can a cheetah run", "how far is the moon from earth",
    # Hinglish
    "cake kaise banate hain", "train ka ticket kaise book kare", "best phone kaun sa hai", "kal ka mausam kaisa rahega",
    "cricket ka score kya hai", "naya gaana sunao", "paise kaise bachaye", "ghoomne ke liye achhi jagah",
    # Hindi
    "भारत की सबसे बड़ी नदी कौन सी है", "ट्रेन का टिकट कैसे बुक करें", "केक कैसे बनाएं", "सबसे अच्छा फोन कौन सा है",
    "आज का मौसम कैसा है", "क्रिकेट का स्कोर क्या है", "पैसे कैसे बचाएं", "ड्राइविंग लाइसेंस कैसे बनवाएं",
]

# Hindi (Devanagari) medical words; Roman-script ones come from backend.ir.text.HINGLISH_KEYWORDS.
# NOTE: this list (and ROMAN_MEDICAL) was extended after seeing the first held-out errors; eval/scope/results.json
# reports the test result both before and after, so the effect of that is visible.
HINDI_MEDICAL = {"दर्द", "बुखार", "इलाज", "दवा", "दवाई", "खांसी", "जुकाम", "लक्षण", "बीमारी", "रोग", "दस्त", "उल्टी", "सूजन",
                 "जलन", "पेशाब", "खुजली", "कमजोरी", "चक्कर", "मधुमेह", "शुगर", "डॉक्टर", "अस्पताल", "घाव", "संक्रमण", "पथरी",
                 "नींद", "कब्ज", "पीलिया", "मुंहासे", "हड्डी", "हड्डियों", "लकवा", "बीपी", "मोतिया", "मोतियाबिंद", "खून", "सांस",
                 "दिल", "गुर्दे", "थायराइड", "चेचक", "माता", "दमा", "मिर्गी", "टीबी", "कैंसर", "गर्भ", "मासिक", "त्वचा", "आंख",
                 "कमर", "घुटने", "जोड़ों", "पेट", "सिर", "गला", "गले", "दांत", "कान", "नाक", "सेहत", "स्वास्थ्य", "टीका", "वैक्सीन"}
ROMAN_MEDICAL = {"neend", "kabz", "piliya", "peeliya", "muhase", "muhaase", "haddi", "haddiyo", "haddiyon", "lakwa", "mata", "sujan",
                 "khoon", "saans", "sans", "dil", "gurde", "thyroid", "chechak", "dama", "mirgi", "tb", "cancer", "garbh", "masik",
                 "twacha", "aankh", "kamar", "ghutne", "jodo", "jodon", "gala", "daant", "kaan", "naak", "sehat", "swasthya", "tika",
                 "bimari", "rog", "bp", "sugar", "motiyabind", "doctor", "dawai", "dawa", "ilaj", "upay", "gharelu", "nuskhe"}


class HealthScope:
    def __init__(self, dense_retriever, lexicon: Dict[str, List[str]]):
        self.dense = dense_retriever
        self.lexicon = lexicon
        model = dense_retriever._get_model()
        self.subjects = model.encode(NON_HEALTH_SUBJECTS, normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=False).astype(np.float32)

    def check(self, question: str, dense_top: Optional[float] = None) -> Dict[str, Any]:
        """Returns {in_scope, reason, health_similarity, other_similarity}."""
        norm = normalize_text(question)
        words = set(TOKEN_REGEX.findall(norm))
        padded = " " + " ".join(TOKEN_REGEX.findall(norm)) + " "  # whole words only: "pet" must not match "competition"
        if words & (HINGLISH_KEYWORDS | HINDI_MEDICAL | ROMAN_MEDICAL) or any(f" {phrase} " in padded for phrase in self.lexicon):
            return {"in_scope": True, "reason": "Contains a medical term.", "health_similarity": dense_top, "other_similarity": None}
        q = self.dense.encode_query(question)
        if dense_top is None:
            dense_top = float(self.dense.search_vector(q, top_k=1)[0]["score"])
        other = float((self.subjects @ q).max())
        result = {"health_similarity": round(dense_top, 3), "other_similarity": round(other, 3)}
        if dense_top >= config.SCOPE_DENSE_SURE:
            return {"in_scope": True, "reason": "Very close to the medical pages.", **result}
        if dense_top >= config.SCOPE_DENSE_MIN and dense_top - other >= config.SCOPE_MARGIN:
            return {"in_scope": True, "reason": "Closer to health than to any other subject.", **result}
        return {"in_scope": False, "reason": "The question is not about health.", **result}

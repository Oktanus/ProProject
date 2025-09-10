import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from trnlp import TrnlpWord
from fuzzywuzzy import fuzz
import re
import string
import unicodedata
import numpy as np
import sys

# NLP yardımcıları: stopword, tokenize, normalize
TR_STOPWORDS = {
    "ve", "ile", "de", "da", "mi", "mı", "mu", "mü", "gibi", "çok", "az", "bir", "bu", "şu", "o",
    "çünkü", "fakat", "ancak", "veya", "ya", "yani", "ki", "için", "sonra", "önce", "daha", "en",
    "ben", "sen", "o", "biz", "siz", "onlar", "var", "yok", "değil", "ama", "hem", "ya da"
}
PUNCT_TABLE = str.maketrans({p: " " for p in string.punctuation if p != "_"})

# NLP yardımcıları: normalize, tokenize, stopword temizliği (geri yüklendi)
def nlp_normalize_text(text: str) -> str:
    t = (text or "").lower().translate(PUNCT_TABLE)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def nlp_tokenize(text: str):
    return [t for t in re.split(r"\s+", text) if t]

def nlp_remove_stopwords(tokens):
    return [tok for tok in tokens if tok not in TR_STOPWORDS and len(tok) > 1]

# Genel amaçlı İngilizce->Türkçe anahtar kelime eşleştirici (tüm semptomlar için)
EN2TR_TOKENS = {
    # temel semptomlar
    "itch": ["kaşınt", "kaşın"],
    "itching": ["kaşınt", "kaşın"],
    "skin": ["deri", "cilt"],
    "rash": ["dökünt", "kızarıklık", "kızar"],
    "nodal": ["nodül"],
    "eruptions": ["kabarcık", "püstül"],
    "dischromic": ["renk değiş"],
    "patches": ["leke", "yama"],
    "continuous": ["sürekli"],
    "sneezing": ["hapşır"],
    # watering_from_eyes yanlış pozitifini azaltmak için 'göz' çıkarıldı
    "watering_from_eyes": ["yaşarma", "sulan"],
    "watering": ["sulan", "yaşar"],
    "eyes": ["göz"],
    "eye": ["göz"],
    "shivering": ["titreme"],
    "chills": ["üşüme", "titreme"],
    "stomach": ["mide"],
    "pain": ["ağr", "sız", "acı"],
    "acidity": ["ekşime", "asit"],
    "ulcers": ["ülser", "yara"],
    "tongue": ["dil"],
    "vomiting": ["kus"],
    "cough": ["öksür"],
    "chest": ["göğüs"],
    "fever": ["ateş"],
    "yellowish": ["sar"],
    "yellowing": ["sar"],
    "dark": ["koyu"],
    "urine": ["idrar"],
    "loss": ["kayıp", "azal"],
    "appetite": ["iştah"],
    "abdominal": ["karın", "göbek", "mide"],
    "diarrhoea": ["ishal"],
    "nausea": ["bulantı"],
    "fatigue": ["yorgun", "halsiz"],
    "headache": ["baş ağr"],
    "joint": ["eklem"],
    "muscle": ["kas"],
    "breathlessness": ["nefes darl", "nefes alam"],
    "sweating": ["terle"],
    "mild": ["hafif"],
    "high": ["yüksek"],
    "phlegm": ["balgam"],
    "throat": ["boğaz"],
    "irritation": ["tahriş"],
    "redness": ["kızarıklık", "kızar"],
    "sinus": ["sinüs"],
    "pressure": ["basınç", "baskı"],
    "runny": ["akınt", "akan"],
    "nose": ["burun"],
    "smell": ["koku"],
    "back": ["sırt"],
    "neck": ["boyun"],
    "dizziness": ["baş dön"],
    "fast": ["hızlı", "çabuk"],
    "heart": ["kalp"],
    "rate": ["ritim", "nabız"],
    "rusty": ["paslı"],
    "sputum": ["balgam"],
    "blood": ["kan"],
    # özel birleşik terimler için ipuçları
    "ulcers_on_tongue": ["dil", "ülser", "yara"],
    "watering_from_eyes": ["göz", "yaşarma", "sulan"],
    "polyuria": ["sık idrar", "gece idrar", "çok idrar"],
    # "blurred": ["bulanık"],  # KALDIRILDI - çok genel, yanlış eşleşmelere sebep oluyor
    "distorted": ["bozuk"],
    "vision": ["görme"],
    "increased": ["artmış", "artış", "arttı"],
    "excessive": ["aşırı"],
    "hunger": ["açlık", "acık"],
}

OPTIONAL_EN_TOKENS = {"skin", "mild", "high", "of", "the", "and", "like", "over", "small", "large", "fast", "filled", "loss", "yellowing", "dark", "nodes", "urine", "vision"}
SAFE_SINGLE = {"cough", "vomiting", "nausea", "diarrhoea", "headache", "fatigue", "dizziness", "fever", "chills", "sweating", "congestion"}

def _contains_any(norm_text: str, cues):
    return any(cue in norm_text for cue in cues)

def _en_tokens(en_key: str):
    key = re.sub(r"\s+", " ", en_key.replace("_", " ")).strip().lower()
    return [t for t in re.split(r"[^a-z]+", key) if t]

def _generic_match_en_symptom(en_key: str, norm_text: str) -> bool:
    # Özel kısıtlı anahtar: pain_behind_the_eyes yalnızca yakın kalıp varsa
    if en_key == "pain_behind_the_eyes":
        # göz + (arkasında) + ağr* yakınlığı
        if re.search(r"göz( |lerim|lerimde| aklarımda| aklarında){0,1}.{0,6}arka.{0,6}ağr", norm_text):
            return True
        return False
    if en_key in EN2TR_TOKENS:
        return _contains_any(norm_text, EN2TR_TOKENS[en_key])
    toks = _en_tokens(en_key)
    # watering_from_eyes artık sadece özel listeden eşleşiyor; göz tek başına tetiklememeli
    if toks == ["göz"]:
        return False
    groups = []
    for t in toks:
        if t in OPTIONAL_EN_TOKENS or t in {"of", "the", "and", "with", "in", "on"}:
            continue
        if t in EN2TR_TOKENS:
            groups.append(EN2TR_TOKENS[t])
    if not groups:
        return False
    hits = sum(1 for g in groups if _contains_any(norm_text, g))
    if len(groups) >= 2:
        return hits >= 2
    # tek grupsa yalnız güvenli tekillere izin ver
    return toks[0] in SAFE_SINGLE and hits >= 1

def _resolve_symptom_conflicts(found_set: set, norm_text: str) -> set:
    f = set(found_set)
    if "diarrhoea" in f and "constipation" in f:
        if "ishal" in norm_text:
            f.discard("constipation")
        elif "kabız" in norm_text:
            f.discard("diarrhoea")
    if "weight_loss" in f and "weight_gain" in f:
        if "kilo kayb" in norm_text or "zayıfl" in norm_text:
            f.discard("weight_gain")
        elif "kilo art" in norm_text or "kilo ald" in norm_text:
            f.discard("weight_loss")
    return f

# CSV'yi yükle  
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(current_dir, 'dataset.csv')
df = pd.read_csv(dataset_path)

turkce2ingilizce = {
    # === GENEL SEMPTOMLAR ===
    # Ateş - Fever variations
    "ateş": "high_fever",
    "yüksek ateş": "high_fever",
    "ateşim var": "high_fever",
    "ateşim çıktı": "high_fever",
    "ateşliyim": "high_fever",
    "ateşlendim": "high_fever",
    "vücut sıcaklığım yüksek": "high_fever",
    "hafif ateş": "mild_fever",
    "hafif ateşim var": "mild_fever",
    "az ateşim var": "mild_fever",
    "düşük ateşim var": "mild_fever",
    
    # Yorgunluk - Fatigue variations
    "yorgunluk": "fatigue",
    "yorgunum": "fatigue",
    "yorgun hissediyorum": "fatigue",
    "çok yorgunum": "fatigue",
    "halsizim": "fatigue",
    "halsizlik": "fatigue",
    "enerjim yok": "fatigue",
    "güçsüzüm": "fatigue",
    "bitkinlik": "fatigue",
    "bitkinim": "fatigue",
    "çok halsizim": "fatigue",
    "yorgunluk çekiyorum": "fatigue",
    
    # Baş ağrısı - Headache variations
    "baş ağrısı": "headache",
    "baş ağrım": "headache",
    "baş ağrım var": "headache",
    "başım ağrıyor": "headache",
    "kafam ağrıyor": "headache",
    "başımda zonklama var": "headache",
    "migrenim var": "headache",
    "başım patlayacak gibi": "headache",
    "başıma sancı giriyor": "headache",
    
    # Öksürük - Cough variations
    "öksürük": "cough",
    "öksürüyorum": "cough",
    "öksürüğüm var": "cough",
    "öksürük çıkıyor": "cough",
    "boğazımdan öksürük geliyor": "cough",
    "sürekli öksürüyorum": "cough",
    "kuru öksürük": "cough",
    "kuru kuru öksürüyorum": "cough",
    
    # Bulantı - Nausea variations
    "bulantı": "nausea",
    "bulantım var": "nausea",
    "midem bulanıyor": "nausea",
    "kusacağım": "nausea",
    "kusma hissim var": "nausea",
    "kusmaca": "nausea",
    "kusacak gibi oluyorum": "nausea",
    "midem kalkıyor": "nausea",
    "iğreniyorum": "nausea",
    "mide bulantısı": "nausea",
    
    # Kusma - Vomiting variations
    "kusma": "vomiting",
    "kusuyorum": "vomiting",
    "kustum": "vomiting",
    "kusmaya başladım": "vomiting",
    "içindekiler geliyor": "vomiting",
    "kusmak istiyorum": "vomiting",
    
    # === AĞRI SEMPTOMLAR ===
    # Karın ağrısı - Abdominal pain variations
    "karın ağrısı": "abdominal_pain",
    "karınımda ağrı": "abdominal_pain",  
    "karınım ağrıyor": "abdominal_pain",
    "karnım ağrıyor": "abdominal_pain",
    "karın krampları": "abdominal_pain",
    "karınımda kramplar": "abdominal_pain",
    
    # Mide ağrısı - Stomach pain variations
    "mide ağrısı": "stomach_pain",
    "midem ağrıyor": "stomach_pain",
    "midem çok ağrıyor": "stomach_pain",
    "mideme kramp giriyor": "stomach_pain",
    
    # Göğüs ağrısı - Chest pain variations
    "göğüs ağrısı": "chest_pain",
    "göğsüm ağrıyor": "chest_pain",
    "göğüste ağrı": "chest_pain",
    "göğüs bölgemde ağrı": "chest_pain",
    
    # Sırt ağrısı - Back pain variations
    "sırt ağrısı": "back_pain", 
    "sırtım ağrıyor": "back_pain",
    "bel ağrısı": "back_pain",
    "belim ağrıyor": "back_pain",
    
    # Boyun ağrısı - Neck pain variations
    "boyun ağrısı": "neck_pain",
    "boynumda ağrı": "neck_pain",
    "boynum ağrıyor": "neck_pain",
    
    # Eklem ağrıları - Joint pain variations
    "eklem ağrısı": "joint_pain",
    "eklemlerimde ağrı": "joint_pain",
    "eklemlerim ağrıyor": "joint_pain",
    "diz ağrısı": "knee_pain",
    "dizim ağrıyor": "knee_pain",
    "kalça ağrısı": "hip_joint_pain",
    "kalçam ağrıyor": "hip_joint_pain",
    
    # Kas ağrısı - Muscle pain variations
    "kas ağrısı": "muscle_pain",
    "kaslarım ağrıyor": "muscle_pain",
    "kas gerilimi": "muscle_pain",
    
    # Boğaz ağrısı - Throat pain variations
    "boğaz ağrısı": "throat_irritation",
    "boğazım ağrıyor": "throat_irritation",
    "boğaz tahrişi": "throat_irritation",
    "boğazda yanma": "throat_irritation",
    
    # === DERI SEMPTOMLAR ===
    # Kaşıntı - Itching variations
    "kaşıntı": "itching",
    "kaşıntılı": "itching",
    "kaşınıyor": "itching",
    "kaşıntım var": "itching",
    "kaşıyor": "itching",
    "kaşınma": "itching",
    "kaşındı": "itching",
    "vücudumda kaşıntı var": "itching",
    "sürekli kaşınıyorum": "itching",
    "derim kaşınıyor": "itching",
    "kaşımaktan rahat edemiyorum": "itching",
    
    # Cilt döküntüsü - Skin rash variations
    "cilt döküntüsü": "skin_rash",
    "deride döküntü": "skin_rash",
    "deri döküntüsü": "skin_rash",
    "deri döküntüleri": "skin_rash",
    "döküntü": "skin_rash",
    "döküntüler": "skin_rash",
    "döküntüler çıktı": "skin_rash",
    "döküntü çıktı": "skin_rash", 
    "döküntüm var": "skin_rash",
    "döküntülerim var": "skin_rash",
    "deri döküntüsü var": "skin_rash",
    "kabarcıklar": "skin_rash",
    "kabarcık": "skin_rash",
    "deride kabarcık": "skin_rash",
    
    # Nodüler döküntüler - Nodal eruptions
    "nodüler deri döküntüleri": "nodal_skin_eruptions",
    "yumru yumru": "nodal_skin_eruptions",
    "yumru yumru his": "nodal_skin_eruptions", 
    "yumru dokular": "nodal_skin_eruptions",
    "yumrular": "nodal_skin_eruptions",
    "dokunduğumda yumru": "nodal_skin_eruptions",
    "dokunca yumru": "nodal_skin_eruptions",
    
    # Renk değişikliği - Dischromic patches
    "renk değişikliği": "dischromic _patches",
    "cilt rengi değişti": "dischromic _patches",
    "ciltte renk değişimi": "dischromic _patches",
    "deride renk değişikliği": "dischromic _patches",
    
    # Pullanma - Skin peeling
    "pullanma": "skin_peeling",
    "pullanan": "skin_peeling",
    "pul pul dökülme": "skin_peeling",
    "deri soyulması": "skin_peeling",
    "pullu deri": "skin_peeling",
    
    # === SOLUNUM SEMPTOMLAR ===
    # Nefes darlığı - Breathlessness variations
    "nefes darlığı": "breathlessness",
    "nefesim daralıyor": "breathlessness",
    "nefes nefese kalıyorum": "breathlessness",
    "soluk alamıyorum": "breathlessness",
    "havasızlık hissediyorum": "breathlessness",
    "nefes darlığı çekiyorum": "breathlessness",
    "nefes alamıyorum": "breathlessness",
    "nefessizlik": "breathlessness",
    
    # Balgam - Phlegm variations
    "balgam": "phlegm",
    "balgam çıkarıyorum": "phlegm",
    "balgamlı": "phlegm",
    "balgamlı öksürük": "phlegm",
    "balgamlı öksürüğüm var": "phlegm",
    
    # Hapşırma - Sneezing variations
    "sürekli hapşırma": "continuous_sneezing",
    "hapşırıyorum": "continuous_sneezing",
    "hapşırık": "continuous_sneezing",
    "hapşırma": "continuous_sneezing",
    
    # Burun semptomları - Nasal symptoms
    "burun akıntısı": "runny_nose",
    "nezle": "runny_nose",
    "geniz akıntısı": "runny_nose",
    "burun tıkanıklığı": "congestion",
    "burnumda tıkanıklık": "congestion",
    "burun tıkalı": "congestion",
    
    # === İDRAR SEMPTOMLAR ===
    # İşerken yanma - Burning micturition
    "işerken yanma": "burning_micturition",
    "işerken ağrı": "burning_micturition", 
    "işerken acı": "burning_micturition",
    "işeme ağrısı": "burning_micturition",
    "idrarda yanma": "burning_micturition",
    "idrar yaparken ağrı": "burning_micturition",
    "yanarak işeme": "burning_micturition",
    "ağrıyarak işeme": "burning_micturition",
    "yanıyor": "burning_micturition",
    "işeme yanıyor": "burning_micturition",
    "işerken yanıyor": "burning_micturition",
    "işerken ağrıyor": "burning_micturition",
    "işerken yanıyor ve ağrıyor": "burning_micturition",
    
    # Sık idrara çıkma - Polyuria
    "sık idrara çıkma": "polyuria",
    "sık sık idrara çıkma": "polyuria",
    "sık idrara çıkıyorum": "polyuria",
    "sık sık idrara çıkıyorum": "polyuria",
    "sık işeme": "polyuria",
    "sık sık işeme": "polyuria",
    "sık işiyorum": "polyuria",
    "gece idrara kalkma": "polyuria",
    "çok idrara çıkma": "polyuria",
    "sürekli işeme ihtiyacı duyuyorum": "polyuria",
    "gece defalarca uyanıp tuvalete gidiyorum": "polyuria",
    "çok sık idrar yapıyorum": "polyuria",
    "mesanem hiç dolmuyor gibi": "polyuria",
    "devamlı işiyorum": "polyuria",
    "sürekli tuvalete çıkıyorum": "polyuria",
    
    # İdrar kokusu - Foul smell of urine
    "kötü kokulu idrar": "foul_smell_of_urine",
    "idrar kokusu": "foul_smell_of_urine",
    "idrar kokuyor": "foul_smell_of_urine",
    "kötü kokuyor": "foul_smell_of_urine",
    "idrarım kokuyor": "foul_smell_of_urine",
    "idrarım kötü kokuyor": "foul_smell_of_urine",
    
    # Sürekli idrar hissi - Continuous feel of urine
    "sürekli işeme hissi": "continuous_feel_of_urine",
    "sürekli tuvalete gitme": "continuous_feel_of_urine",
    "sürekli tuvalete gitme hissi": "continuous_feel_of_urine",
    "tuvalete gitme hissi": "continuous_feel_of_urine",
    
    # İdrar rengi - Urine color
    "koyu idrar": "dark_urine",
    "koyu renkli idrar": "dark_urine",
    "bulanık idrar": "yellow_urine",
    "sarı idrar": "yellow_urine",
    
    # Az idrar - Spotting urination
    "damla damla işeme": "spotting_ urination",
    "çok az işeme": "spotting_ urination",
    "az işeme": "spotting_ urination",
    "çok az işiyorum": "spotting_ urination",
    
    # === DİYABET SEMPTOMLAR ===
    # Susama - Excessive thirst
    "çok susama": "excessive_thirst",
    "aşırı susama": "excessive_thirst",
    "susuyorum": "excessive_thirst",
    "çok susuyorum": "excessive_thirst",
    
    # Açlık - Excessive hunger
    "aşırı açlık": "excessive_hunger",
    "çok açlık": "excessive_hunger",
    "aşırı açım": "excessive_hunger",
    "çok açım": "excessive_hunger",
    "aşırı acıkma": "excessive_hunger",
    "çok aç olma": "excessive_hunger",
    
    # İştah artışı - Increased appetite
    "iştah artışı": "increased_appetite",
    "iştahım arttı": "increased_appetite",
    
    # Görme bozukluğu - Blurred vision
    "bulanık görme": "blurred_and_distorted_vision",
    "bulanık ve bozuk görme": "blurred_and_distorted_vision",
    "görmede bulanıklık": "blurred_and_distorted_vision",
    "bulanık görüyorum": "blurred_and_distorted_vision",
    
    # Kilo değişimi - Weight changes
    "kilo kaybı": "weight_loss",
    "kilo verme": "weight_loss", 
    "kilo veriyorum": "weight_loss",
    "zayıflama": "weight_loss",
    "zayıflıyorum": "weight_loss",
    "kilo artışı": "weight_gain",
    
    # === SİNDİRİM SEMPTOMLAR ===
    # İshal - Diarrhoea
    "ishal": "diarrhoea",
    "karnım bozuk": "diarrhoea",
    "tuvalete koşuyorum": "diarrhoea",
    "su gibi tuvaletim var": "diarrhoea",
    "ishal oldum": "diarrhoea",
    "sürekli tuvalet": "diarrhoea",
    
    # Kabızlık - Constipation
    "kabızlık": "constipation",
    "kabızım": "constipation",
    "tuvalete çıkamıyorum": "constipation",
    
    # İştah kaybı - Loss of appetite
    "iştahsızlık": "loss_of_appetite",
    "iştah kaybı": "loss_of_appetite",
    "iştahım yok": "loss_of_appetite",
    
    # Hazımsızlık - Indigestion
    "hazımsızlık": "indigestion",
    "mide ekşiliği": "acidity",
    
    # === SİSTEMİK SEMPTOMLAR ===
    # Titreme - Chills/Shivering
    "titreme": "chills",
    "titriyorum": "shivering",
    "üşüme": "chills",
    "üşüyorum": "chills",
    
    # Terleme - Sweating
    "terleme": "sweating",
    "terliyorum": "sweating",
    "aşırı terleme": "sweating",
    
    # Baş dönmesi - Dizziness
    "baş dönmesi": "dizziness",
    "başım dönüyor": "dizziness",
    "sersemliyim": "dizziness",
    "sersemlik": "dizziness",
    
    # === GÖZ SEMPTOMLAR ===
    "göz kızarıklığı": "redness_of_eyes",
    "kızarmış gözler": "redness_of_eyes",
    "göz ağrısı": "pain_behind_the_eyes",
    "göz arkası ağrı": "pain_behind_the_eyes",
    "gözden yaş": "watering_from_eyes",
    "göz yaşarması": "watering_from_eyes",
    "göz yaşarıyor": "watering_from_eyes",
    "göz sarılığı": "yellowing_of_eyes",
    
    # === ÖZEL SEMPTOMLAR ===
    # Tırnak sorunları - Nail problems
    "tırnaklarda çukurcuklar": "small_dents_in_nails",
    "tırnak çukurcukları": "small_dents_in_nails",
    "tırnaklarda çukurlar": "small_dents_in_nails",
    "tırnak çukurları": "small_dents_in_nails",
    "tırnak iltihabı": "inflammatory_nails",
    
    # Sarılık - Yellowing
    "sarılık": "yellowish_skin",
    
    # Sinüs - Sinus
    "sinüs baskısı": "sinus_pressure",
    "sinüs ağrısı": "sinus_pressure",
    
    # Koku kaybı - Loss of smell
    "koku alamama": "loss_of_smell",
    
    # Kas güçsüzlüğü - Muscle weakness
    "kas güçsüzlüğü": "muscle_weakness",
    "kas erimesi": "muscle_weakness",
    
    # Kalp - Heart
    "kalp çarpıntısı": "fast_heart_rate",
    "hızlı kalp atışı": "fast_heart_rate",
    "çarpıntı": "palpitations",
    
    # Dil - Tongue
    "dil yarası": "ulcers_on_tongue",
    "dil ülseri": "ulcers_on_tongue",
    "ağızda yara": "ulcers_on_tongue",
    
    # Kramp - Cramps
    "kramp": "cramps",
    "kasılma": "cramps",
    
    # Karın şişkinliği
    "karın şişkinliği": "distention_of_abdomen",
    
    # Görme bozukluğu
    "görme bozukluğu": "visual_disturbances",
    
    # Boğaz yamaları
    "boğazda yama": "patches_in_throat",
    "boğazda beyaz leke": "patches_in_throat",
    
    # Kan şekeri
    "kan şekeri dengesizliği": "irregular_sugar_level",
    
    # Paslı balgam
    "paslı balgam": "rusty_sputum",
    "kanlı balgam": "rusty_sputum",
    
    # Uykusuzluk
    "uykusuzluk": "insomnia",
    
    # Depresyon
    "depresyon": "depression",
    
    # Anksiyete  
    "anksiyete": "anxiety",
    
    # === DAHA AZ YAYGN SEMPTOMLAR ===
    # Uyuşukluk - Lethargy
    "uyuşukluk": "lethargy",
    "uyuşukum": "lethargy",
    
    # Huzursuzluk - Restlessness
    "huzursuzluk": "restlessness",
    "huzursuzum": "restlessness",
    
    # Ruh hali değişimleri
    "ruh hali değişimi": "mood_swings",
    "ruh halim değişiyor": "mood_swings",
    "ruh hali dalgalanmaları": "mood_swings",
    
    # Konsantrasyon eksikliği
    "konsantrasyon eksikliği": "lack_of_concentration",
    "konsantre olamıyorum": "lack_of_concentration",
    
    # Denge kaybı
    "unutkanlık": "loss_of_balance",  # bu eski eşleme yanlıştı, düzeltiliyor
    "denge kaybı": "loss_of_balance",
    "dengesizlik": "unsteadiness",
    "dengesizim": "unsteadiness",
    "dönme hissi": "spinning_movements",
    
    # Morarma - Bruising
    "morluk": "bruising",
    "çürük": "bruising", 
    "morarma": "bruising",
    
    # Su toplanan yara - Blister
    "kabarcık": "blister",
    "su toplanması": "blister",
    
    # Siyah nokta - Blackheads
    "sivilce": "blackheads",
    "kara nokta": "blackheads",
    "siyah nokta": "blackheads",
    
    # El ayak soğukluğu
    "ellerde soğukluk": "cold_hands_and_feets",
    "ayaklarda soğukluk": "cold_hands_and_feets",
    "eller ayaklar soğuk": "cold_hands_and_feets",
    
    # Şişlikler - Swelling
    "bacaklarda şişlik": "swollen_legs",
    "bacak şişliği": "swollen_legs",
    "kan damarları şişmiş": "swollen_blood_vessels",
    "şişmiş kan damarları": "swollen_blood_vessels",
    "baldırda belirgin damarlar": "prominent_veins_on_calf",
    "yüz ve gözlerde şişlik": "puffy_face_and_eyes",
    "yüz şişliği": "puffy_face_and_eyes",
    "göz şişliği": "puffy_face_and_eyes",
    "el ve ayaklarda şişlik": "swollen_extremeties",
    "eklem şişliği": "swelling_joints",
    
    # Tiroit - Thyroid
    "büyümüş tiroit": "enlarged_thyroid",
    "tiroit büyümesi": "enlarged_thyroid",
    
    # Tırnak - Nails
    "kırılgan tırnaklar": "brittle_nails",
    "tırnaklar kırılgan": "brittle_nails",
    
    # Aile öyküsü
    "ailede benzer hastalık öyküsü": "family_history",
    "aile geçmişi": "family_history",
    
    # Alkol öyküsü
    "alkol kullanım öyküsü": "history_of_alcohol_consumption",
    "alkol içiyorum": "history_of_alcohol_consumption",
    
    # Sıvı fazlalığı
    "sıvı fazlalığı": "fluid_overload",
    "vücudumda sıvı birikimi": "fluid_overload",
    
    # Kas erimesi
    "kas erimesi": "muscle_wasting",
    "kaslarım eriyor": "muscle_wasting",
    
    # Kan transfüzyonu
    "kan transfüzyonu alma": "receiving_blood_transfusion",
    "kan aldım": "receiving_blood_transfusion",
    
    # Steril olmayan enjeksiyon
    "steril olmayan enjeksiyon alma": "receiving_unsterile_injections",
    "hijyenik olmayan iğne": "receiving_unsterile_injections",
    
    # Lenf düğümleri
    "lenf düğümlerinde şişlik": "swelled_lymph_nodes",
    "lenf bezlerinde şişlik": "swelled_lymph_nodes",
    
    # Adet düzensizliği
    "adet düzensizliği": "abnormal_menstruation",
    "adetim düzensiz": "abnormal_menstruation",
    
    # Karaciğer yetmezliği
    "akut karaciğer yetmezliği": "acute_liver_failure",
    "karaciğer yetmezliği": "acute_liver_failure",
    
    # Bilinç değişikliği
    "bilinç değişikliği": "altered_sensorium",
    "bilincim bulanık": "altered_sensorium",
    
    # Kanlı dışkı
    "kanlı dışkı": "bloody_stool",
    "dışkımda kan": "bloody_stool",
    
    # Koma
    "koma": "coma",
    "bilinci kapalı": "coma",
    
    # Dudak semptomları
    "dudaklarda kuruma ve karıncalanma": "drying_and_tingling_lips",
    "dudaklar kuru": "drying_and_tingling_lips",
    
    # Evlilik dışı ilişkiler
    "evlilik dışı ilişkiler": "extra_marital_contacts",
    
    # İrin dolu sivilceler
    "irin dolu sivilceler": "pus_filled_pimples",
    "irinli sivilceler": "pus_filled_pimples",
    
    # Kabuklanma
    "kabuklanma": "scurring",
    "kabuğa dönme": "scurring",
    
    # Peltek konuşma
    "peltek konuşma": "slurred_speech",
    "konuşma bozukluğu": "slurred_speech",
    
    # Toksik görünüm
    "toksik görünüm": "toxic_look_(typhos)",
    "hasta görünüm": "toxic_look_(typhos)",
    
    # Tek taraflı güçsüzlük
    "tek taraflı güçsüzlük": "weakness_of_one_body_side",
    "bir tarafım güçsüz": "weakness_of_one_body_side",
    
    # Sarı kabuklu akıntı
    "sarı kabuklu akıntı": "yellow_crust_ooze",
    "sarı akıntı": "yellow_crust_ooze",
    
    # Hareket kısıtlılığı
    "hareket kısıtlılığı": "movement_stiffness",
    "hareket edemiyorum": "movement_stiffness",
    
    # Ağrılı yürüme
    "ağrılı yürüme": "painful_walking",
    "yürürken ağrı": "painful_walking",
    
    # Gaz çıkarma
    "gaz çıkarma": "passage_of_gases",
    "gazlarım çıkıyor": "passage_of_gases",
    
    # Kızarıklık
    "kızarıklık": "redness_of_eyes",
    
    # Kol bacak güçsüzlüğü
    "kol ve bacaklarda güçsüzlük": "weakness_in_limbs",
    "ekstremitelerimde güçsüzlük": "weakness_in_limbs",
    
    # Keyifsizlik
    "keyifsizlik": "malaise",
    "keyifsizim": "malaise",
    
    # Boyun tutulması
    "boyun tutulması": "stiff_neck",
    "boynum tutuldu": "stiff_neck",
    
    # Sinirlilik
    "sinirlilik": "irritability",
    "sinirliyim": "irritability",
    
    # Gümüşi pullanma
    "gümüşi pullanma": "silver_like_dusting",
    "gümüş gibi pullanma": "silver_like_dusting",
    
    # Vücutta kırmızı döküntüler
    "vücutta kırmızı döküntüler": "red_spots_over_body",
    "kırmızı döküntüler": "red_spots_over_body",
    
    # Dehidratasyon
    "dehidratasyon": "dehydration",
    "sıvı kaybı": "dehydration",
    
    # Balgam türleri
    "koyu kıvamlı balgam": "mucoid_sputum",
    "balgamda kan": "blood_in_sputum",
    
    # Mesane rahatsızlığı
    "mesane rahatsızlığı": "bladder_discomfort",
    "mesane ağrısı": "bladder_discomfort",
    
    # Obezite
    "obezite": "obesity",
    "kiloluyum": "obesity",
    
    # Burun kanaması
    "burun kanaması": "bloody_nose",
    "burnumdan kan geliyor": "bloody_nose",
    
    # İrritasyon
    "tahriş": "irritation",
    "cilt tahrişi": "irritation",
}

# Ensure fixes applied even if earlier dictionary persists
try:
    turkce2ingilizce.update({
        "ateşim çıktı": "high_fever",
        "hafif ateş": "high_fever",
        "ateşim var": "high_fever",
        "ateşliyim": "high_fever",
        "ateşlendim": "high_fever",
        "yüksek ateş": "high_fever",
        "baş ağrısı": "headache",
        "baş ağrım": "headache",
        "baş ağrım var": "headache",
        "başım ağrıyor": "headache",
        "baş dönmesi": "dizziness",
        "başım dönüyor": "dizziness",
        "sersemliyim": "dizziness",
        "boğaz ağrısı": "throat_irritation",
        "boğazım ağrıyor": "throat_irritation",
        "kaşıyor": "itching",
        "kaşınma": "itching",
        "kaşındı": "itching",
        # Mantar enfeksiyonu semptomları - Genişletilmiş
        "yumru yumru": "nodal_skin_eruptions",
        "yumru yumru his": "nodal_skin_eruptions", 
        "yumru dokular": "nodal_skin_eruptions",
        "yumrular": "nodal_skin_eruptions",
        "kabarcıklar": "skin_rash",
        "kabarcık": "skin_rash",
        "deride kabarcık": "skin_rash",
        "cilt rengi değişti": "dischromic _patches",
        "renk değişikliği": "dischromic _patches",
        "ciltte renk değişimi": "dischromic _patches",
        "deride renk değişikliği": "dischromic _patches",
        "dokundugumda yumru": "nodal_skin_eruptions",
        "dokunduğumda yumru": "nodal_skin_eruptions",
        "göz kızarıklığı": "redness_of_eyes",
        "göz ağrısı": "pain_behind_the_eyes",
        "boğaz ağrısı": "throat_pain",
        "burun tıkanıklığı": "congestion",
        "burun kanaması": "bloody_nose",
        "terleme": "sweating",
        "ellerde soğukluk": "cold_hands_and_feets",
        "ayaklarda soğukluk": "cold_hands_and_feets",
        "nezle": "runny_nose",
        "geniz akıntısı": "runny_nose",
        # Diabetes-related symptoms - Genişletilmiş
        "sık idrara çıkma": "polyuria",
        "sık sık idrara çıkma": "polyuria",
        "sık idrara çıkıyorum": "polyuria",
        "sık sık idrara çıkıyorum": "polyuria",
        "sık işeme": "polyuria",
        "sık sık işeme": "polyuria",
        "sık işiyorum": "polyuria",
        "çok susama": "excessive_thirst",
        "aşırı susama": "excessive_thirst",
        "susuyorum": "excessive_thirst",
        "çok susuyorum": "excessive_thirst",
        "aşırı açlık": "excessive_hunger",
        "çok açlık": "excessive_hunger",
        "aşırı açım": "excessive_hunger",
        "çok açım": "excessive_hunger",
        "kilo verme": "weight_loss", 
        "kilo veriyorum": "weight_loss",
        "zayıflama": "weight_loss",
        "zayıflıyorum": "weight_loss",
        "gece idrara kalkma": "polyuria",
        "çok idrara çıkma": "polyuria",
        "bulanık görme": "blurred_and_distorted_vision",
        "bulanık ve bozuk görme": "blurred_and_distorted_vision",
        "görmede bulanıklık": "blurred_and_distorted_vision",
        "aşırı acıkma": "excessive_hunger",
        "iştah artışı": "increased_appetite",
        "iştahım arttı": "increased_appetite",
    })
    turkce2ingilizce.pop("el titremesi", None)
except Exception:
    pass
    turkce2ingilizce.update({
        "burun akıntısı": "runny_nose",
        "titreme": "chills",
        "halsizlik": "fatigue",
        "kuru öksürük": "cough",
        "nezle": "runny_nose",
        "geniz akıntısı": "runny_nose",
        "kaşıntılı": "itching",
        "deri döküntüsü": "skin_rash",
        "deri döküntüleri": "skin_rash",
        "döküntü": "skin_rash",
        "döküntüler": "skin_rash",
        "döküntüler çıktı": "skin_rash",
        "döküntü çıktı": "skin_rash", 
        "döküntüm var": "skin_rash",
        "döküntülerim var": "skin_rash",
        "pullanma": "skin_peeling",
        "pullanan": "skin_peeling",
        "pul pul dökülme": "skin_peeling",
        "deri soyulması": "skin_peeling",
        "pullu deri": "skin_peeling",
        "tırnaklarda çukurcuklar": "small_dents_in_nails",
        "tırnak çukurcukları": "small_dents_in_nails",
        "tırnaklarda çukurlar": "small_dents_in_nails",
        "tırnak çukurları": "small_dents_in_nails",
        "tırnak iltihabı": "inflammatory_nails",
        "sık idrara çıkma": "polyuria",
        "sık sık idrara çıkma": "polyuria",
        "sık idrara çıkıyorum": "polyuria",
        "sık sık idrara çıkıyorum": "polyuria",
        "gece idrara kalkma": "polyuria",
        "çok idrara çıkma": "polyuria",
        "bulanık görme": "blurred_and_distorted_vision",
        "bulanık ve bozuk görme": "blurred_and_distorted_vision",
        "görmede bulanıklık": "blurred_and_distorted_vision",
        "aşırı acıkma": "excessive_hunger",
        "iştah artışı": "increased_appetite",
        "iştahım arttı": "increased_appetite",
        
        # Eksik önemli semptomlar ekleniyor
        "mide ağrısı": "stomach_pain",
        "sırt ağrısı": "back_pain", 
        "bel ağrısı": "back_pain",
        "boyun ağrısı": "neck_pain",
        "diz ağrısı": "knee_pain",
        "kalça ağrısı": "hip_joint_pain",
        "hafif ateş": "mild_fever",
        "nefessizlik": "breathlessness",
        "sersemlik": "dizziness",
        "uyuşukluk": "lethargy",
        "huzursuzluk": "restlessness",
        "ruh hali değişimi": "mood_swings",
        "konsantrasyon eksikliği": "lack_of_concentration",
        "unutkanlık": "loss_of_balance",
        "kızarıklık": "redness_of_eyes",
        "morluk": "bruising",
        "çürük": "bruising", 
        "kabarcık": "blister",
        "su toplanması": "blister",
        "sivilce": "blackheads",
        "kara nokta": "blackheads",
        "işerken yanma": "burning_micturition",
        "işerken ağrı": "burning_micturition", 
        "işerken yanma": "burning_micturition",
        "işerken acı": "burning_micturition",
        "işeme ağrısı": "burning_micturition",
        "idrarda yanma": "burning_micturition",
        "idrar yaparken ağrı": "burning_micturition",
        "yanarak işeme": "burning_micturition",
        "sürekli işeme hissi": "continuous_feel_of_urine",
        "sürekli tuvalete gitme": "continuous_feel_of_urine",
        "sürekli tuvalete gitme hissi": "continuous_feel_of_urine",
        "tuvalete gitme hissi": "continuous_feel_of_urine",
        "koyu idrar": "dark_urine",
        "koyu renkli idrar": "dark_urine",
        "bulanık idrar": "yellow_urine",  # cloudy_urine yerine mevcut kodu kullan
        "kötü kokulu idrar": "foul_smell_of_urine",
        "idrar kokusu": "foul_smell_of_urine",
        "idrar kokuyor": "foul_smell_of_urine",
        "kötü kokuyor": "foul_smell_of_urine",
        "idrarım kokuyor": "foul_smell_of_urine",
        "idrarım kötü kokuyor": "foul_smell_of_urine",
        "damla damla işeme": "spotting_ urination",
        "çok az işeme": "spotting_ urination",
        "az işeme": "spotting_ urination",
        "çok az işiyorum": "spotting_ urination",
        "sarı idrar": "yellow_urine",
        "görme bozukluğu": "visual_disturbances",
        "göz sarılığı": "yellowing_of_eyes",
        "göz arkası ağrı": "pain_behind_the_eyes",
        "gözden yaş": "watering_from_eyes",
        "göz yaşarması": "watering_from_eyes",
        "kızarmış gözler": "redness_of_eyes",
        "hapşırık": "continuous_sneezing",
        "boğaz tahrişi": "throat_irritation",
        "boğazda yanma": "throat_irritation",
        "sinüs baskısı": "sinus_pressure",
        "sinüs ağrısı": "sinus_pressure", 
        "koku alamama": "loss_of_smell",
        "kas güçsüzlüğü": "muscle_weakness",
        "kas erimesi": "muscle_weakness",
        "boğazda yama": "patches_in_throat",
        "boğazda beyaz leke": "patches_in_throat",
        "kalp çarpıntısı": "fast_heart_rate",
        "hızlı kalp atışı": "fast_heart_rate",
        "kan şekeri dengesizliği": "irregular_sugar_level",
        "paslı balgam": "rusty_sputum",
        "kanlı balgam": "rusty_sputum",
        "üşüme": "chills",
        "aşırı terleme": "sweating",
        "iştah kaybı": "loss_of_appetite",
        "aşırı açlık": "excessive_hunger",
        "çok aç olma": "excessive_hunger",
        "dil yarası": "ulcers_on_tongue",
        "dil ülseri": "ulcers_on_tongue",
        "ağızda yara": "ulcers_on_tongue",
        "hazımsızlık": "indigestion",
        "mide ekşiliği": "acidity",
        "kramp": "cramps",
        "kasılma": "cramps",
        "karın şişkinliği": "distention_of_abdomen",
        
        # Doğal konuşma ifadeleri
        "halsizim": "fatigue",
        "çok yorgunum": "fatigue",
        "başım ağrıyor": "headache",
        "ateşim var": "high_fever",
        "öksürüyorum": "cough",
        "kusuyorum": "vomiting",
        "bulantım var": "nausea",
        "karınım ağrıyor": "abdominal_pain",
        "midem ağrıyor": "stomach_pain",
        "sırtım ağrıyor": "back_pain",
        "kaşınıyor": "itching",
        "deri döküntüsü var": "skin_rash",
        "sık sık tuvalete çıkıyorum": "polyuria",
        "işerken yanıyor": "burning_micturition",
        "işerken ağrıyor": "burning_micturition",
        "işerken yanıyor ve ağrıyor": "burning_micturition",
        "yanarak işeme": "burning_micturition",
        "ağrıyarak işeme": "burning_micturition",
        "yanıyor": "burning_micturition",  # Basit form
        "işeme yanıyor": "burning_micturition",
        "bulanık görüyorum": "blurred_and_distorted_vision",
        "göz yaşarıyor": "watering_from_eyes",
        "nefes alamıyorum": "breathlessness",
        "göğsüm ağrıyor": "chest_pain",
        "ateşim çıktı": "high_fever",
        "üşüyorum": "chills",
        "titriyorum": "shivering",
        "terliyorum": "sweating",
        "iştahım yok": "loss_of_appetite",
        
        # Ateş varyasyonları
        "ateşim çıktı": "high_fever",
        "vücut sıcaklığım yüksek": "high_fever",
        "ateşlendim": "high_fever",
        "hafif ateşim var": "mild_fever",
        "az ateşim var": "mild_fever",
        "düşük ateşim var": "mild_fever",
        
        # Baş ağrısı varyasyonları
        "kafam ağrıyor": "headache",
        "başımda zonklama var": "headache",
        "migrenim var": "headache",
        "başım patlayacak gibi": "headache",
        "başıma sancı giriyor": "headache",
        
        # Öksürük varyasyonları
        "boğazımdan öksürük geliyor": "cough",
        "sürekli öksürüyorum": "cough",
        "kuru kuru öksürüyorum": "cough",
        "balgam çıkarıyorum": "phlegm",
        "balgamlı öksürüğüm var": "phlegm",
        
        # Nefes varyasyonları
        "nefesim daralıyor": "breathlessness",
        "nefes nefese kalıyorum": "breathlessness",
        "soluk alamıyorum": "breathlessness",
        "havasızlık hissediyorum": "breathlessness",
        "nefes darlığı çekiyorum": "breathlessness",
        
        # Bulantı varyasyonları
        "midem bulanıyor": "nausea",
        "kusacak gibi oluyorum": "nausea",
        "midem kalkıyor": "nausea",
        "kusma hissim var": "nausea",
        "iğreniyorum": "nausea",
        
        # Kusma varyasyonları
        "kusmaya başladım": "vomiting",
        "içindekiler geliyor": "vomiting",
        "kusmak istiyorum": "vomiting",
        
        # İshal varyasyonları
        "karnım bozuk": "diarrhoea",
        "tuvalete koşuyorum": "diarrhoea",
        "su gibi tuvaletim var": "diarrhoea",
        "ishal oldum": "diarrhoea",
        "sürekli tuvalet": "diarrhoea",
        
        # Yorgunluk varyasyonları
        "çok halsizim": "fatigue",
        "enerjim yok": "fatigue",
        "bitkinim": "fatigue",
        "yorgunluk çekiyorum": "fatigue",
        "güçsüzüm": "fatigue",
        
        # Kaşıntı varyasyonları
        "vücudumda kaşıntı var": "itching",
        "sürekli kaşınıyorum": "itching",
        "derim kaşınıyor": "itching",
        "kaşımaktan rahat edemiyorum": "itching",
        
        # Sık idrara çıkma varyasyonları
        "sürekli işeme ihtiyacı duyuyorum": "polyuria",
        "gece defalarca uyanıp tuvalete gidiyorum": "polyuria",
        "çok sık idrar yapıyorum": "polyuria",
        "mesanem hiç dolmuyor gibi": "polyuria",
        "devamlı işiyorum": "polyuria",
    })
    turkce2ingilizce.pop("el titremesi", None)
except Exception:
    pass

# EN -> TR ters sözlük (ilk görüleni al)
# (Hibrit ekleme sonrası blok yukarı kaydığı için yeniden oluşturuluyor)
en_to_tr = {}
for tr, en in turkce2ingilizce.items():
    en_to_tr.setdefault(en, tr)

# Özel TR karşılıklar (UTI ve diğerleri)
_EN_TO_TR_OVERRIDES = {
    "burning_micturition": "idrar yaparken yanma",
    "bladder_discomfort": "mesane rahatsızlığı",
    "foul_smell_of_urine": "kötü kokulu idrar",
    "continuous_feel_of_urine": "sürekli idrar hissi",
    "polyuria": "sık idrara çıkma",
    "blurred_and_distorted_vision": "bulanık ve bozuk görme",
    "obesity": "obezite",
    "irregular_sugar_level": "kan şekeri düzensizliği",
    "loss_of_appetite": "iştahsızlık",
    "abdominal_pain": "karın ağrısı",
    "stomach_pain": "mide ağrısı",
    "back_pain": "sırt ağrısı",
    "neck_pain": "boyun ağrısı",
    "joint_pain": "eklem ağrısı",
    "muscle_pain": "kas ağrısı",
    "throat_pain": "boğaz ağrısı",
    "chest_pain": "göğüs ağrısı",
    "yellowing_of_eyes": "göz aklarında sararma",
    "yellowish_skin": "ciltte sararma",
    "dark_urine": "koyu renk idrar",
    "blood_in_sputum": "balgamda kan",
    "mucoid_sputum": "koyu kıvamlı balgam",
    "rusty_sputum": "paslı balgam",
    "rusty sputum": "paslı balgam",
    "sinus_pressure": "sinüs basıncı",
    "runny_nose": "burun akıntısı",
    "congestion": "burun tıkanıklığı",
    "redness_of_eyes": "göz kızarıklığı",
    "pain_behind_the_eyes": "göz arkasında ağrı",
    "mild_fever": "hafif ateş",
    "high_fever": "yüksek ateş",
    "dehydration": "dehidratasyon (sıvı kaybı)",
    "indigestion": "hazımsızlık",
    "acidity": "mide ekşimesi",
    "ulcers_on_tongue": "dilde ülser",
    "continuous_sneezing": "sürekli hapşırma",
    "shivering": "titreme",
    "chills": "üşüme",
    "watering_from_eyes": "gözlerde yaşarma",
    "malaise": "keyifsizlik",
    "weakness_in_limbs": "kol ve bacaklarda güçsüzlük",
    "loss_of_balance": "denge kaybı",
    "lack_of_concentration": "konsantrasyon eksikliği",
    "stiff_neck": "boyun tutulması",
    "irritability": "sinirlilik",
    "restlessness": "huzursuzluk",
    "lethargy": "uyușukluk",
    "diarrhoea": "ishal",
    "constipation": "kabızlık",
    "skin_rash": "cilt döküntüsü",
    "skin_peeling": "deri soyulması",
    "small_dents_in_nails": "tırnaklarda çukurcuklar",
    "inflammatory_nails": "tırnak iltihabı",
    "silver_like_dusting": "gümüşi pullanma",
    "passage_of_gases": "gaz çıkarma",
    "belly_pain": "karın ağrısı",
    "fast_heart_rate": "hızlı kalp atımı (taşikardi)",
    "cold_hands_and_feets": "eller ve ayaklarda soğukluk",
    "increased_appetite": "iştah artışı",
    "excessive_hunger": "aşırı acıkma",
    "weight_gain": "kilo artışı",
    "weight_loss": "kilo kaybı",
    "headache": "baş ağrısı",
    "nausea": "bulantı",
    "vomiting": "kusma",
    "cough": "öksürük",
    "fatigue": "yorgunluk",
    "dizziness": "baş dönmesi",
    "red_spots_over_body": "vücutta kırmızı döküntüler",
    # Eksik kalan bazı semptomlar (takip soruları TR görünsün diye)
    "unsteadiness": "dengesizlik",
    "spinning_movements": "dönme hissi",
    # Ek kapsamlı semptom çevirileri (veri seti tam kapsama)
    "hip_joint_pain": "kalça eklem ağrısı",
    "knee_pain": "diz ağrısı",
    "swelling_joints": "eklem şişliği",
    "movement_stiffness": "hareket kısıtlılığı",
    "painful_walking": "ağrılı yürüme",
    "bruising": "morarma",
    "swollen_legs": "bacaklarda şişlik",
    "swollen_blood_vessels": "şişmiş kan damarları",
    "prominent_veins_on_calf": "baldırda belirgin damarlar",
    "puffy_face_and_eyes": "yüz ve gözlerde şişlik",
    "enlarged_thyroid": "büyümüş tiroit",
    "brittle_nails": "kırılgan tırnaklar",
    "swollen_extremeties": "el ve ayaklarda şişlik",
    "family_history": "ailede benzer hastalık öyküsü",
    "history_of_alcohol_consumption": "alkol kullanım öyküsü",
    "distention_of_abdomen": "karında şişkinlik",
    "fluid_overload": "sıvı fazlalığı",
    "loss_of_smell": "koku kaybı",
    "muscle_wasting": "kas erimesi",
    "receiving_blood_transfusion": "kan transfüzyonu alma",
    "receiving_unsterile_injections": "steril olmayan enjeksiyon alma",
    "swelled_lymph_nodes": "lenf düğümlerinde şişlik",
    "spotting_ urination": "idrarda lekelenme",
    # Kullanıcı geri bildirimiyle eklenenler
    "abnormal_menstruation": "adet düzensizliği",
    "acute_liver_failure": "akut karaciğer yetmezliği",
    "altered_sensorium": "bilinç değişikliği",
    "blackheads": "siyah nokta",
    "blister": "kabarcık",
    "bloody_stool": "kanlı dışkı",
    "coma": "koma",
    "cramps": "kramp",
    "drying_and_tingling_lips": "dudaklarda kuruma ve karıncalanma",
    "extra_marital_contacts": "evlilik dışı ilişkiler",
    "anxiety": "anksiyete",
    "depression": "depresyon",
    # Rapor edilen kalan 8 semptom
    "mood_swings": "ruh hali dalgalanmaları",
    "pus_filled_pimples": "irin dolu sivilceler",
    "scurring": "kabuklanma",
    "slurred_speech": "peltek konuşma",
    "toxic_look_(typhos)": "toksik görünüm (tifüs)",
    "visual_disturbances": "görme bozuklukları",
    "weakness_of_one_body_side": "tek taraflı güçsüzlük",
    "yellow_crust_ooze": "sarı kabuklu akıntı",
}

# Kelime düzeyi EN->TR (geniş kapsama için)
_EN_WORD_TR = {
    "itch": "kaşıntı", "itching": "kaşıntı", "skin": "cilt", "rash": "döküntü",
    "nodal": "nodüler", "eruptions": "erüpsiyon", "dischromic": "renk değişikliği",
    "patches": "yamalar", "continuous": "sürekli", "sneezing": "hapşırma",
    "watering": "yaşarma", "eyes": "gözler", "eye": "göz", "shivering": "titreme",
    "chills": "üşüme", "stomach": "mide", "abdominal": "karın", "pain": "ağrı",
    "acidity": "ekşime", "ulcers": "ülserler", "ulcer": "ülser", "tongue": "dil",
    "vomiting": "kusma", "nausea": "bulantı", "cough": "öksürük", "phlegm": "balgam",
    "chest": "göğüs", "fever": "ateş", "high": "yüksek", "mild": "hafif",
    "yellowish": "sarılık", "yellowing": "sararma", "dark": "koyu", "urine": "idrar",
    "loss": "kayıp", "appetite": "iştah", "fatigue": "yorgunluk",
    "headache": "baş ağrısı", "joint": "eklem", "muscle": "kas",
    "breathlessness": "nefes darlığı", "throat": "boğaz", "irritation": "tahriş",
    "redness": "kızarıklık", "sinus": "sinüs", "pressure": "basınç",
    "runny": "akıntılı", "nose": "burun", "smell": "koku", "foul": "kötü", "back": "sırt",
    "neck": "boyun", "dizziness": "baş dönmesi", "sweating": "terleme",
    "weight": "kilo", "gain": "artışı", "blurred": "bulanık", "distorted": "bozuk",
    "vision": "görme", "increased": "artmış", "excessive": "aşırı", "hunger": "açlık",
    "decreased": "azalmış", "inflammation": "iltihap", "small": "küçük",
    "dents": "çukurcuklar", "nails": "tırnaklar", "peeling": "soyulma",
    "silver": "gümüş", "like": "benzeri", "dusting": "pul pul dökülme",
    "congestion": "tıkanıklık", "palpitations": "çarpıntı",
    # Eklenen semptom kelimeleri
    "unsteadiness": "dengesizlik",
    "spinning": "dönme",
    "movements": "hareketleri",
    # Yaygın tekil/çoğul ve bağlam kelimeleri
    "hip": "kalça",
    "knee": "diz",
    "movement": "hareket",
    "stiffness": "tutukluk",
    "painful": "ağrılı",
    "walking": "yürüme",
    "bruising": "morarma",
    "swollen": "şişmiş",
    "swelling": "şişlik",
    "leg": "bacak",
    "legs": "bacaklar",
    "vessels": "damarlar",
    "prominent": "belirgin",
    "calf": "baldır",
    "puffy": "şiş",
    "face": "yüz",
    "enlarged": "büyümüş",
    "thyroid": "tiroit",
    "brittle": "kırılgan",
    "extremeties": "ekstremiteler",
    "history": "öyküsü",
    "alcohol": "alkol",
    "consumption": "kullanımı",
    "fluid": "sıvı",
    "overload": "fazlalığı",
    "distention": "şişkinlik",
    "abdomen": "karın",
    "urination": "idrar yapma",
    "spotting": "lekelenme",
    "lymph": "lenf",
    "nodes": "düğümler",
    "wasting": "erimesi",
    # 8 eksik semptom için parça kelimeler
    "mood": "ruh hali",
    "swings": "dalgalanmaları",
    "pus": "irin",
    "filled": "dolu",
    "pimples": "sivilceler",
    "scurring": "kabuklanma",
    "slurred": "peltek",
    "speech": "konuşma",
    "toxic": "toksik",
    "look": "görünüm",
    "visual": "görme",
    "disturbances": "bozuklukları",
    "weakness": "güçsüzlük",
    "one": "bir",
    "body": "vücut",
    "side": "taraf",
    "yellow": "sarı",
    "crust": "kabuk",
    "ooze": "akıntı",
}

def _auto_tr_from_en(en_code: str) -> str:
    # Hem alt çizgi hem boşlukla ayrılmış kodları destekle
    code = (en_code or "").strip().lower().replace("__", "_")
    parts = re.split(r"[_\s]+", code)
    tr_tokens = []
    for p in parts:
        if not p:
            continue
        tr = _EN_WORD_TR.get(p, None)
        if tr is None:
            tr = p
        tr_tokens.append(tr)
    text = " ".join(tr_tokens)
    text = text.replace("sarılık gözler", "gözlerde sararma")
    text = text.replace("gümüş benzeri pul pul dökülme", "gümüşi pullanma")
    return text.strip()

# Tüm semptomları bul (normalize: strip+lower)
symptom_cols = [col for col in df.columns if col.startswith('Symptom')]

def _norm_sym(x):
    s = str(x).strip().lower()
    return s if s and s != 'nan' else None

all_symptoms_set = set()
for col in symptom_cols:
    for v in df[col].dropna():
        s = _norm_sym(v)
        if s:
            all_symptoms_set.add(s)
all_symptoms = sorted(list(all_symptoms_set))

# Tüm veri seti semptomları için TR karşılıklarını önceden hazırla
FULL_EN_TO_TR_MAP = {}
for s in all_symptoms:
    if s in _EN_TO_TR_OVERRIDES:
        FULL_EN_TO_TR_MAP[s] = _EN_TO_TR_OVERRIDES[s]
    elif s in en_to_tr:
        FULL_EN_TO_TR_MAP[s] = en_to_tr[s]
    else:
        FULL_EN_TO_TR_MAP[s] = _auto_tr_from_en(s)

def _log_untranslated_symptoms():
    """Geliştirici görünümü: Türkçesi eksik/İngilizce görünen semptomları listele."""
    try:
        missing = []
        for s in all_symptoms:
            tr = FULL_EN_TO_TR_MAP.get(s, "")
            if not tr:
                missing.append(s)
            else:
                # Gerçekten çevrilmemişse: TR metin ham koda (veya alt çizgisiz boşluklu haline) eşitse işaretle
                raw = s
                raw_spaced = s.replace("_", " ")
                if tr.strip().lower() in {raw, raw_spaced}:
                    missing.append(s)
        if missing:
            preview = ", ".join(missing[:20])
            tail = " ..." if len(missing) > 20 else ""
            print(f"Uyarı (TR çeviri kapsama): {len(missing)} semptomun Türkçesi eksik görünüyor: {preview}{tail}")
    except Exception:
        pass

# Geliştiriciye kapsama raporu
_log_untranslated_symptoms()

# Her satır için one-hot semptom vektörü (normalize edilerek)
def encode_symptoms(row):
    present = set()
    for v in row[symptom_cols].dropna():
        s = _norm_sym(v)
        if s:
            present.add(s)
    return [1 if s in present else 0 for s in all_symptoms]

X = df.apply(encode_symptoms, axis=1, result_type='expand')
X.columns = all_symptoms
y = df['Disease']

def extract_symptoms_from_text(text):
    """
    Gelişmiş NLP ile Türkçe şikayet metninden semptom kodlarını çıkartır.
    - Normalizasyon, stopword temizliği
    - N-gram (1-3) adayları ile sözlük eşleşmesi (çok kelimelide sadece tam eşleşme)
    - Fuzzy sadece tek kelimede ve yüksek eşikle
    - Genel amaçlı İngilizce->Türkçe anahtar kelime eşleştirici (tüm semptomlar)
    """
    norm = nlp_normalize_text(text)
    tokens = nlp_remove_stopwords(nlp_tokenize(norm))

    # Sözlüğü normalize ederek hazırla (TR -> EN)
    lexicon = []
    for tr, en in turkce2ingilizce.items():
        tr_norm = nlp_normalize_text(tr)
        lexicon.append((tr_norm, en))

    found = set()

    # 1) Doğrudan cümlede sözlük terimi geçiyor mu? (kelime sınırları ile)
    for tr_norm, en in lexicon:
        pattern = r"(?<!\w)" + re.escape(tr_norm) + r"(?!\w)"
        if re.search(pattern, norm):
            found.add(en)

    # 2) N-gram eşleşmesi (1-3)
    max_n = 3
    for n in range(1, max_n + 1):
        for i in range(0, max(0, len(tokens) - n + 1)):
            ngram = " ".join(tokens[i:i + n])
            for tr_norm, en in lexicon:
                if ngram == tr_norm:
                    found.add(en)
                else:
                    # Fuzzy sadece tek kelime için ve yüksek eşik ile (yanlış eşleşmeleri önlemek için)
                    if n == 1 and len(ngram) >= 4 and fuzz.ratio(ngram, tr_norm) >= 92:
                        # Potansiyel yanlış eşleşmeleri engelle
                        if not (ngram == "bulanık" and tr_norm == "bulantı"):
                            found.add(en)

    # 3) Kök bazlı esneklik (AŞIRI EŞLEMEYE NEDEN OLDUĞU İÇİN KAPATILDI)
    # Eğer tekrar açmak isterseniz, belirli semptom kümeleri için sınırlı kullanın.

    # 4) Net ipucu yoksa bazı riskli semptomları at
    risky = {
        "pain_behind_the_eyes": ["göz ağr", "gözde ağr", "gözüm", "gözlerim"],
        "abdominal_pain": ["karın", "mide", "göbek"],
        "bloody_nose": ["burun kan", "kanama", "kan geliyor"],
    "chest_pain": ["göğüs ağr", "göğsüm ağr", "göğüste ağr"],
    # Vertigo/dengesizlik ile ilişkili semptomların gereksiz tetiklenmesini azalt
    "loss_of_balance": ["denge kayb", "dengesiz", "denge bozul"],
    }
    to_remove = set()
    for sym, cues in risky.items():
        if sym in found:
            if not any(cue in norm for cue in cues):
                to_remove.add(sym)
    found -= to_remove

    # 5) Psoriasis hedefli ipuçları
    # tırnak + çukur* => small_dents_in_nails; tırnak + iltihap* => inflammatory_nails
    if "tırnak" in norm and ("çukur" in norm or "çukurcuk" in norm or "çukurlu" in norm or "çukurlar" in norm or "çukurcuklar" in norm):
        found.add("small_dents_in_nails")
    if "tırnak" in norm and ("iltihap" in norm or "iltihabı" in norm or "iltihaplı" in norm):
        found.add("inflammatory_nails")

    # 6) Diabetes odaklı ipuçları - Genişletilmiş
    if "idrar" in norm and ("sık" in norm or "gece" in norm or "çok" in norm):
        found.add("polyuria")
    if "sık sık işi" in norm or "sık işi" in norm:
        found.add("polyuria") 
    if "bulanık gör" in norm or "görmede bulanıklık" in norm or "bulanık ve bozuk gör" in norm or "görüşüm bulanık" in norm or "görüş bulanık" in norm:
        found.add("blurred_and_distorted_vision")
    if "aşırı acık" in norm or "çok açım" in norm or "aşırı açım" in norm:
        found.add("excessive_hunger")
    if "iştah art" in norm or "iştahım artt" in norm:
        found.add("increased_appetite")
    if "çok susuyorum" in norm or "aşırı susama" in norm or "susuyorum" in norm:
        found.add("excessive_thirst")
    if "kilo veriyorum" in norm or "zayıflıyorum" in norm or "zayıflama" in norm:
        found.add("weight_loss")

    # 6b) UTI odaklı ipuçları - Genişletilmiş
    if ("idrar" in norm or "işer" in norm or "işeme" in norm) and ("yanma" in norm or "ağr" in norm):
        found.add("burning_micturition")
    if ("işer" in norm or "işeme" in norm) and ("ağr" in norm or "acı" in norm):
        found.add("burning_micturition")
    if "mesane" in norm and ("rahats" in norm or "ağr" in norm or "bask" in norm):
        found.add("bladder_discomfort")
    if (("kötü" in norm and "koku" in norm and "idrar" in norm) or "kötü kokulu idrar" in norm):
        found.add("foul_smell_of_urine")
    if ("bulanık" in norm and "idrar" in norm) or "bulanık idrar" in norm:
        found.add("yellow_urine")  # Bulanık idrar semptomunu mevcut kod ile ekle
    if "sürekli" in norm and ("idrar" in norm or "idrara" in norm) and ("hissi" in norm or "hiss" in norm):
        found.add("continuous_feel_of_urine")

    # 6c) Jaundice / Hepatik ipuçları (sararma + koyu idrar)
    if ("sararm" in norm or "sarılık" in norm) and ("cilt" in norm or "cild" in norm or "göz" in norm):
        found.add("yellowish_skin")
    if ("koyu" in norm or "koyulaş" in norm) and "idrar" in norm:
        found.add("dark_urine")
    if ("göz" in norm and "sararm" in norm) or "gözlerde sararma" in norm or "göz aklarında sararma" in norm:
        found.add("yellowish_skin")

    # 6d) Mantar enfeksiyonu ipuçları
    if ("yumru" in norm and ("his" in norm or "dokul" in norm or "dokundu" in norm)) or "yumru yumru" in norm:
        found.add("nodal_skin_eruptions")
    if ("renk" in norm and ("değiş" in norm or "değişti" in norm or "değişim" in norm)) and ("cilt" in norm or "deri" in norm):
        found.add("dischromic _patches") 
    if ("kabarcık" in norm or "kabarc" in norm) and ("deri" in norm or "cilt" in norm):
        found.add("skin_rash")

    # 7) Genel amaçlı eşleştirici: veri setindeki her semptom için anahtar kelime araması
    for en_key in all_symptoms:
        if en_key in found:
            continue
        if _generic_match_en_symptom(en_key, norm):
            found.add(en_key)

    # Çelişki çözümü
    found = _resolve_symptom_conflicts(found, norm)

    found_list = list(found)
    # Yalnızca Türkçe olarak göster
    try:
        tr_list = []
        for s in found_list:
            tr = FULL_EN_TO_TR_MAP.get(s)
            if not tr:
                if s in _EN_TO_TR_OVERRIDES:
                    tr = _EN_TO_TR_OVERRIDES[s]
                elif s in en_to_tr:
                    tr = en_to_tr[s]
                else:
                    tr = _auto_tr_from_en(s)
            tr_list.append(tr)
        print("Çıkarılan semptomlar:", tr_list)
    except Exception:
        print("Çıkarılan semptomlar:", found_list)
    return found_list

# Hastalıkları encode et
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Hastalık -> semptom seti haritası (skorlayıcı için)
disease_symptom_sets = {}
for _, row in df.iterrows():
    dis = row['Disease']
    sset = disease_symptom_sets.setdefault(dis, set())
    for col in symptom_cols:
        val = row.get(col)
        if pd.notna(val):
            s = _norm_sym(val)
            if s:
                sset.add(s)

# Model eğit (DecisionTree yerine RandomForest, overfitting azaltma)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', max_depth=12, min_samples_leaf=3)
model.fit(X_train, y_train)

# Test doğruluğu
y_pred = model.predict(X_test)
print("Model doğruluğu (accuracy):", accuracy_score(y_test, y_pred))

# # Kullanıcıdan semptom al
# user_input = input("Semptomlarınızı virgülle ayırarak girin (ör: itching, skin_rash): ").split(',')
# user_input = [s.strip() for s in user_input]

# user_vec = [1 if s in user_input else 0 for s in all_symptoms]
# user_df = pd.DataFrame([user_vec], columns=all_symptoms)

# --- Dinamik takip soruları için ayarlar ---
CONFIDENCE_THRESHOLD = 0.55  # yeterli güven eşiği (ham veya hibrit için)
MIN_INPUT_CONFIDENCE = 0.05  # çok düşük ise metni yeniden iste
MAX_FOLLOWUP_QUESTIONS = 7   # en fazla sorulacak ek soru
TOP_DISEASES_FOR_QUESTIONS = 3  # her turda kaç aday hastalığa bakılacak
NON_INFORMATIVE_SYMPTOMS = {"fatigue","headache","nausea","fever","cough","vomiting","chills"}
USE_HYBRID_SCORE = True      # Hibrit skor (proba + örtüşme) aktif
HYBRID_ALPHA = 0.65          # proba ağırlığı

# Rariteleri (kaç hastalıkta geçiyor) önceden hesapla
symptom_document_freq = {}
for dis, sset in disease_symptom_sets.items():
    for s in sset:
        symptom_document_freq[s] = symptom_document_freq.get(s, 0) + 1
TOTAL_DISEASES = len(disease_symptom_sets)

asked_symptoms = set()

# CLI çalıştır sadece script olarak çağrıldığında
if __name__ == "__main__":
    # Kullanıcıdan serbest Türkçe metin al
    user_text = input("Şikayetinizi Türkçe yazınız: ").lower()
    user_symptoms = extract_symptoms_from_text(user_text)
else:
    # Module import edildiğinde CLI çalıştırma
    pass
HYBRID_ALPHA = 0.65          # proba ağırlığı

# Rariteleri (kaç hastalıkta geçiyor) önceden hesapla
symptom_document_freq = {}
for dis, sset in disease_symptom_sets.items():
    for s in sset:
        symptom_document_freq[s] = symptom_document_freq.get(s, 0) + 1
TOTAL_DISEASES = len(disease_symptom_sets)

asked_symptoms = set()

def _symptom_to_tr(sym):
    # Önce önceden hazırlanmış tam haritaya bak
    tr = FULL_EN_TO_TR_MAP.get(sym)
    if tr:
        return tr
    # Emniyet için geri dönüşler
    if sym in _EN_TO_TR_OVERRIDES:
        return _EN_TO_TR_OVERRIDES[sym]
    if sym in en_to_tr:
        return en_to_tr[sym]
    return _auto_tr_from_en(sym)

# Hastalık adları için TR eşlemeleri ve otomatik yedek
_DISEASE_TR_OVERRIDES = {
    "Fungal infection": "Mantar enfeksiyonu",
    "Allergy": "Alerji",
    "GERD": "Gastroözofageal reflü (GERD)",
    "Chronic cholestasis": "Kronik kolestaz",
    "Drug Reaction": "İlaç reaksiyonu",
    "Peptic ulcer diseae": "Peptik ülser hastalığı",
    "Diabetes ": "Diyabet",
    "Gastroenteritis": "Gastroenterit",
    "Bronchitis": "Bronşit",
    "Hypertension": "Hipertansiyon",
    "Migraine": "Migren",
    # PPV özel çeviri ve olası varyantlar
    "Paroxysmal Positional Vertigo": "Paroksismal pozisyonel vertigo",
    "Paroxysmal positional vertigo": "Paroksismal pozisyonel vertigo",
    "Paroymsal Positional Vertigo": "Paroksismal pozisyonel vertigo",
    "Paroymsal positional vertigo": "Paroksismal pozisyonel vertigo",
    "Cervical spondylosis": "Servikal spondiloz",
    "Jaundice": "Sarılık",
    "Malaria": "Sıtma",
    "Dengue": "Dang humması",
    "Typhoid": "Tifo",
    "Common Cold": "Soğuk algınlığı",
    "Pneumonia": "Zatürre",
    "Dimorphic hemmorhoids(piles)": "Hemoroid",
    "Heart attack": "Kalp krizi",
    "Paralysis (brain hemorrhage)": "Felç (beyin kanaması)",
    "Psoriasis": "Sedef hastalığı",
    "Varicose veins": "Varis",
    "Urinary tract infection": "İdrar yolu enfeksiyonu",
    "Arthritis": "Artrit",
    "Hepatitis A": "Hepatit A",
    "Hepatitis B": "Hepatit B",
    "Hepatitis C": "Hepatit C",
    "Hepatitis D": "Hepatit D",
    "Hepatitis E": "Hepatit E",
    "Alcoholic hepatitis": "Alkolik hepatit",
    "Tuberculosis": "Tüberküloz",
    "Chicken pox": "Su çiçeği",
    "Dysentry": "Dizanteri",
    "Impetigo": "İmpetigo",
    "Osteoarthristis": "Osteoartrit",
    "Hyperthyroidism": "Hipertiroidi",
    "Hypothyroidism": "Hipotiroidi",
    "Hypoglycemia": "Hipoglisemi",
    "Bronchial Asthma": "Bronşiyal astım",
}

_DISEASE_WORD_TR = {
    "fungal": "mantar", "infection": "enfeksiyonu", "chronic": "kronik", "cholestasis": "kolestaz",
    "drug": "ilaç", "reaction": "reaksiyonu", "peptic": "peptik", "ulcer": "ülser", "disease": "hastalığı",
    "diabetes": "diyabet", "gastroenteritis": "gastroenterit", "bronchitis": "bronşit", "hypertension": "hipertansiyon",
    "migraine": "migren", "cervical": "servikal", "spondylosis": "spondiloz", "jaundice": "sarılık",
    "malaria": "sıtma", "dengue": "dang humması", "typhoid": "tifo", "common": "soğuk", "cold": "algınlığı",
    "pneumonia": "zatürre", "heart": "kalp", "attack": "krizi", "paralysis": "felç", "brain": "beyin", "hemorrhage": "kanaması",
    "psoriasis": "sedef hastalığı", "varicose": "varis", "veins": "damarları", "urinary": "idrar", "tract": "yolu",
    "arthritis": "artrit", "hepatitis": "hepatit", "alcoholic": "alkolik", "tuberculosis": "tüberküloz",
    "chicken": "su", "pox": "çiçeği", "dysentry": "dizanteri", "impetigo": "impetigo", "osteoarthristis": "osteoartrit",
    "bronchial": "bronşiyal", "asthma": "astım",
}

def _disease_to_tr(name: str) -> str:
    if name in _DISEASE_TR_OVERRIDES:
        return _DISEASE_TR_OVERRIDES[name]
    # normalize and try token mapping
    key = name.strip().lower().replace("(", " ").replace(")", " ").replace("/", " ")
    # Özel: verisetinden gelen bozuk ppv etiketi
    if key == "vertigo paroymsal positional vertigo":
        return "Paroksismal pozisyonel vertigo"
    tokens = re.split(r"[^a-z]+", key)
    out = []
    for t in tokens:
        if not t:
            continue
        out.append(_DISEASE_WORD_TR.get(t, t))
    tr = " ".join(out).strip()
    return tr if tr else name

def _compute_probs(current_syms):
    vec = [1 if s in current_syms else 0 for s in all_symptoms]
    df_vec = pd.DataFrame([vec], columns=all_symptoms)
    probs = model.predict_proba(df_vec)[0]
    return probs, df_vec

def _select_followup_symptom(cand_diseases, current_syms):
    candidates = []
    current_set = set(current_syms)
    for dis in cand_diseases:
        missing = disease_symptom_sets.get(dis, set()) - current_set
        for m in missing:
            if m in asked_symptoms:
                continue
            candidates.append(m)
    if not candidates:
        return None
    informative = [s for s in candidates if s not in NON_INFORMATIVE_SYMPTOMS]
    pool = informative if informative else candidates
    return pool[0]

def _print_top_probs(probs, k=5):
    idx = np.argsort(probs)[::-1][:k]
    parts = []
    for i in idx:
        d = le.inverse_transform([model.classes_[i]])[0]
        parts.append(f"{_disease_to_tr(d)}:{probs[i]:.2f}")
    print("Güncel olasılıklar (ilk %d): %s" % (len(idx), ", ".join(parts)))

def _hybrid_scores(user_syms, probs):
    """Ham model olasılıkları ile (rarite ağırlıklı) örtüşme skorunu birleştir.
    overlap_ratio_weighted = sum( w_s ) / sum( w_s_disease )  (sadece mevcut kullanıcı semptomları için)
    w_s = 1 / log(2 + df)
    """
    user_set = set(user_syms)
    disease_list = [le.inverse_transform([c])[0] for c in model.classes_]
    hybrid = []
    for idx, dis in enumerate(disease_list):
        dset = disease_symptom_sets.get(dis, set())
        if not dset:
            overlap_weighted = 0.0
        else:
            num = 0.0
            denom = 0.0
            for s in dset:
                w = 1.0 / np.log(2 + symptom_document_freq.get(s, 1))
                denom += w
                if s in user_set:
                    num += w
            overlap_weighted = num / denom if denom > 0 else 0.0
        if USE_HYBRID_SCORE:
            sc = HYBRID_ALPHA * probs[idx] + (1 - HYBRID_ALPHA) * overlap_weighted
        else:
            sc = probs[idx]
        hybrid.append((dis, probs[idx], overlap_weighted, sc))
    hybrid.sort(key=lambda x: x[3], reverse=True)
    return hybrid

def _print_top_hybrid(user_syms, probs, k=5):
    rows = _hybrid_scores(user_syms, probs)[:k]
    line = ", ".join([f"{_disease_to_tr(d)}:p={p:.2f}|ov={ov:.2f}|h={h:.2f}" for d,p,ov,h in rows])
    print(f"Hibrit skorlar (ilk {len(rows)}): {line}")

def _entropy(p_vec):
    eps = 1e-12
    p = np.clip(p_vec, eps, 1.0)
    return -float(np.sum(p * np.log(p)))

def _info_gain_best_symptom(user_syms, probs):
    """Top aday hastalıklardaki eksik semptomlardan bilgi kazancı en yüksek olanı seç."""
    disease_list = [le.inverse_transform([c])[0] for c in model.classes_]
    # Normalize: probs sum to 1 already; select top candidate diseases limit
    top_idx = np.argsort(probs)[::-1][:TOP_DISEASES_FOR_QUESTIONS]
    candidate_diseases = [disease_list[i] for i in top_idx]
    # Toplam entropi
    H_before = _entropy(probs[top_idx] / probs[top_idx].sum())
    user_set = set(user_syms)
    sym_candidates = set()
    for dis in candidate_diseases:
        sym_candidates |= (disease_symptom_sets.get(dis, set()) - user_set)
    if not sym_candidates:
        return None
    best_sym = None
    best_ig = 0.0
    sub_probs = probs[top_idx]
    norm_sub = sub_probs / sub_probs.sum()
    # Harita: dis -> normalized prob
    dis_prob = {candidate_diseases[i]: norm_sub[i] for i in range(len(candidate_diseases))}
    for s in sym_candidates:
        # P(s=1) = sum P(d) * I(s in d)
        p_s1 = sum(dis_prob[d] for d in candidate_diseases if s in disease_symptom_sets.get(d, set()))
        p_s0 = 1 - p_s1
        if p_s1 < 0.05 or p_s0 < 0.05:  # düşük bilgi; atla
            continue
        # Dağılımlar
        # P(d|s=1) ∝ P(d) I(s in d)
        p_d_given_s1 = []
        for d in candidate_diseases:
            if s in disease_symptom_sets.get(d, set()):
                p_d_given_s1.append(dis_prob[d])
            else:
                p_d_given_s1.append(0.0)
        p_d_given_s1 = np.array(p_d_given_s1)
        if p_d_given_s1.sum() > 0:
            p_d_given_s1 /= p_d_given_s1.sum()
        else:
            continue
        # P(d|s=0)
        p_d_given_s0 = []
        for d in candidate_diseases:
            if s in disease_symptom_sets.get(d, set()):
                p_d_given_s0.append(0.0)
            else:
                p_d_given_s0.append(dis_prob[d])
        p_d_given_s0 = np.array(p_d_given_s0)
        if p_d_given_s0.sum() > 0:
            p_d_given_s0 /= p_d_given_s0.sum()
        else:
            continue
        H_after = p_s1 * _entropy(p_d_given_s1) + p_s0 * _entropy(p_d_given_s0)
        ig = H_before - H_after
        if ig > best_ig:
            best_ig = ig
            best_sym = s
    return best_sym

    # CLI execution geçici olarak devre dışı - sadece Flask API'si çalışacak
    print("CLI modülü import edildi, Flask kullanımına hazır.")

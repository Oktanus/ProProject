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
    "blurred": ["bulanık"],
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
    "kaşıntı": "itching",
    "kaşıntılı": "itching",  # new synonym
    "deride döküntü": "skin_rash",
    "deri döküntüsü": "skin_rash",  # new synonym
    "deri döküntüleri": "skin_rash",  # new synonym
    "döküntü": "skin_rash",  # new synonym
    # Psoriasis-related peeling/flaking
    "pullanma": "skin_peeling",
    "pullanan": "skin_peeling",
    "pul pul dökülme": "skin_peeling",
    "deri soyulması": "skin_peeling",
    "pullu deri": "skin_peeling",
    # Nail findings
    "tırnaklarda çukurcuklar": "small_dents_in_nails",
    "tırnak çukurcukları": "small_dents_in_nails",
    "tırnaklarda çukurlar": "small_dents_in_nails",
    "tırnak çukurları": "small_dents_in_nails",
    "tırnak iltihabı": "inflammatory_nails",
    "kaşıntı": "itching",
    "cilt döküntüsü": "skin_rash",
    "nodüler deri döküntüleri": "nodal_skin_eruptions",
    "renk değişikliği": "dischromic _patches",
    "sürekli hapşırma": "continuous_sneezing",
    "burun akıntısı": "runny_nose",  # FIXED from shivering -> runny_nose
    "titreme": "chills",              # FIXED from shivering -> chills
    "yüksek ateş": "high_fever",
    "ateş": "high_fever",
    "baş ağrısı": "headache",
    "sarılık": "yellowish_skin",
    "karın ağrısı": "abdominal_pain",
    "mide bulantısı": "nausea",
    "kas ağrısı": "muscle_pain",
    "eklem ağrısı": "joint_pain",
    "yorgunluk": "fatigue",
    "halsizlik": "fatigue",            # new synonym
    "iştahsızlık": "loss_of_appetite",
    "ishal": "diarrhoea",
    "kabızlık": "constipation",
    "kilo kaybı": "weight_loss",
    "kilo verme": "weight_loss",
    "kilo vermek": "weight_loss", 
    "zayıflama": "weight_loss",
    "zayıfladım": "weight_loss",
    "ağırlık kaybı": "weight_loss",
    "kilo artışı": "weight_gain",
    "öksürük": "cough",
    "kuru öksürük": "cough",           # new synonym
    "balgamlı öksürük": "phlegm",
    "nefes darlığı": "breathlessness",
    "göğüs ağrısı": "chest_pain",
    "çarpıntı": "palpitations",
    "baş dönmesi": "dizziness",
    "uykusuzluk": "insomnia",
    "depresyon": "depression",
    "anksiyete": "anxiety",
    "bulantı": "nausea",
    "kusma": "vomiting",
    "deride döküntü": "skin_rash",
    "kaşınma": "itching",
    "göz kızarıklığı": "redness_of_eyes",
    "göz ağrısı": "pain_behind_the_eyes",
    "boğaz ağrısı": "throat_pain",
    "burun tıkanıklığı": "congestion",
    "burun kanaması": "bloody_nose",
    # removed: "el titremesi": "shivering",
    "terleme": "sweating",
    "ellerde soğukluk": "cold_hands_and_feets",
    "ayaklarda soğukluk": "cold_hands_and_feets",
    # additional runny nose colloquials
    "nezle": "runny_nose",
    "geniz akıntısı": "runny_nose",
    # Diabetes-related symptoms
    "sık idrara çıkma": "polyuria",
    "sık sık idrara çıkma": "polyuria",
    "sık idrara çıkıyorum": "polyuria",
    "sık sık idrara çıkıyorum": "polyuria",
    "gece idrara kalkma": "polyuria",
    "çok idrara çıkma": "polyuria",
    "sık sık işiyorum": "polyuria",
    "sık işiyorum": "polyuria",
    "çok işiyorum": "polyuria",
    "sürekli işeme": "polyuria",
    "sık tuvalete çıkma": "polyuria",
    "bulanık görme": "blurred_and_distorted_vision",
    "bulanık ve bozuk görme": "blurred_and_distorted_vision",
    "görmede bulanıklık": "blurred_and_distorted_vision",
    "aşırı acıkma": "excessive_hunger",
    "aşırı açım": "excessive_hunger",
    "çok acıkıyorum": "excessive_hunger",
    "sürekli açım": "excessive_hunger",
    "aşırı açlık": "excessive_hunger",
    "çok açlık hissediyorum": "excessive_hunger",
    "iştah artışı": "increased_appetite",
    "iştahım arttı": "increased_appetite",
    # Mantar enfeksiyonu için ek kelimeler
    "yumru yumru": "nodal_skin_eruptions",
    "yumrulu": "nodal_skin_eruptions", 
    "yumru": "nodal_skin_eruptions",
    "cildin rengi değişti": "dischromic _patches",
    "döküntüler çıktı": "skin_rash",
    "döküntüler": "skin_rash",
    
    # Ağrı ile ilgili eksik semptomlar
    "sırt ağrısı": "back_pain",
    "sırtım ağrıyor": "back_pain",
    "belim ağrıyor": "back_pain",
    "sırtta ağrı": "back_pain",
    "belde ağrı": "back_pain",
    "omurga ağrısı": "back_pain",
    
    "karnım ağrıyor": "abdominal_pain",
    "midem ağrıyor": "abdominal_pain",
    "karında ağrı": "abdominal_pain",
    "midede ağrı": "abdominal_pain",
    "karın bölgesi ağrıyor": "abdominal_pain",
    
    "göğsüm ağrıyor": "chest_pain",
    "göğüste ağrı": "chest_pain",
    "kalp bölgesi ağrıyor": "chest_pain",
    "göğüs kafesi ağrıyor": "chest_pain",
    
    "başım ağrıyor": "headache",
    "kafam ağrıyor": "headache",
    "başta ağrı": "headache",
    "kafa ağrısı": "headache",
    
    "eklemlerim ağrıyor": "joint_pain",
    "eklemlerde ağrı": "joint_pain",
    "oynaklarım ağrıyor": "joint_pain",
    "oynak ağrısı": "joint_pain",
    
    "boğazım ağrıyor": "throat_irritation",
    "gırtlağım acıyor": "throat_irritation",
    "yutkunmak acıyor": "throat_irritation",
    "boğazda ağrı": "throat_irritation",
    
    # Nefes ve öksürük ile ilgili
    "nefes alamıyorum": "breathlessness",
    "soluk almakta zorlanıyorum": "breathlessness",
    "havası kesildi": "breathlessness",
    "soluk darlığı": "breathlessness",
    "solumada güçlük": "breathlessness",
    
    "öksürüyorum": "cough",
    "öksürmek": "cough",
    "öksürme": "cough",
    "boğaza kaçtı": "cough",
    
    # Ateş ile ilgili
    "ateşim var": "high_fever",
    "ateşlendim": "high_fever", 
    "ateşim çıktı": "high_fever",
    "yanan vücut": "high_fever",
    "vücudum yanıyor": "high_fever",
    
    # Mide ile ilgili
    "bulantım geliyor": "nausea",
    "midem bulanıyor": "nausea",
    "kusmak geliyor": "nausea",
    "mide krizi": "nausea",
    
    "kusuyorum": "vomiting",
    "kustum": "vomiting",
    "kusma krizi": "vomiting",
    "çıkarıyorum": "vomiting",
    
    # Yorgunluk ile ilgili
    "yoruldum": "fatigue",
    "yorgunum": "fatigue",
    "halsizim": "fatigue", 
    "enerjim yok": "fatigue",
    "bitkinim": "fatigue",
    "güçsüzüm": "fatigue",
    
    # Baş dönmesi ile ilgili
    "başım dönüyor": "dizziness",
    "sersemlik": "dizziness",
    "dengeyi kaybettim": "dizziness",
    "dünya dönüyor": "dizziness",
    "sersemledim": "dizziness",
    
    # Cilt ile ilgili
    "kaşınıyor": "itching",
    "kaşıyorum": "itching",
    "kaşınma hissi": "itching",
    "ciltte kaşınma": "itching",
    "tende kaşıntı": "itching",
    
    "ciltte döküntü": "skin_rash",
    "vücudumda leke": "skin_rash",
    "deride çıkıntı": "skin_rash",
    "cilt üzerinde leke": "skin_rash",
    
    # Görme ile ilgili
    "göremiyorum iyi": "blurred_and_distorted_vision",
    "görüşüm bozuldu": "blurred_and_distorted_vision",
    "gözlerim iyi görmüyor": "blurred_and_distorted_vision",
    "net göremiyorum": "blurred_and_distorted_vision",
    
    # Kilo ile ilgili
    "eriyorum": "weight_loss",
    "erimek": "weight_loss",
    "inceldim": "weight_loss",
    "zayıfladım hızla": "weight_loss",
    "ağırlık düştü": "weight_loss",
    
    "şişmanladım": "weight_gain",
    "kilolandım": "weight_gain",
    "ağırlaştım": "weight_gain",
    "kilom arttı": "weight_gain",
    "şişmanlama": "weight_gain",
    
    # Göz ve burun ile ilgili
    "gözlerim sulanıyor": "watering_from_eyes",
    "gözyaşı geliyor": "watering_from_eyes",
    "gözlerimden su akıyor": "watering_from_eyes",
    
    "burnumdan su akıyor": "runny_nose",
    "burnum akıyor": "runny_nose",
    "soğuk aldım": "runny_nose",
    "nezleli": "runny_nose",
    
    # İşeme ile ilgili
    "idrar yaparken yanıyor": "burning_micturition",
    "tuvalete çıkarken acıyor": "burning_micturition",
    "işeme sırasında ağrı": "burning_micturition",
    "sidik yaparken yanma": "burning_micturition",
    
    "çok su içip çok işiyorum": "polyuria",
    "devamlı tuvalete gidiyorum": "polyuria",
    "işeme sıklığı arttı": "polyuria",
    "bel ağrısı": "back_pain",
    "karın ağrısı": "belly_pain",
    "göbek ağrısı": "belly_pain", 
    "kalça ağrısı": "hip_joint_pain",
    "diz ağrısı": "knee_pain",
    "boyun ağrısı": "neck_pain",
    "bağırsak ağrısı": "pain_during_bowel_movements",
    "kakada ağrı": "pain_during_bowel_movements",
    "anüs ağrısı": "pain_in_anal_region",
    "makat ağrısı": "pain_in_anal_region",
    "mide ağrısı": "stomach_pain",
    "midem çok ağrıyor": "stomach_pain",
    
    # Gastroenteritis test metni için özel varyasyonlar
    "bulantım var": "nausea",
    "ishal oldum": "diarrhoea", 
    "karınımda kramplar": "cramps",
    "karında kramplar": "cramps", 
    "kramplar hissediyorum": "cramps",
    "çok susadım": "dehydration",
    "susuzluk hissediyorum": "dehydration",
    "bitkinim": "fatigue",
    "bitkindim": "fatigue",
    
    # Solunum ile ilgili eksik semptomlar
    "sinüs basıncı": "sinus_pressure",
    "sinüzit": "sinus_pressure",
    "boğaz tahriş": "throat_irritation",
    "boğaz tahrişi": "throat_irritation",
    "boğaz yanması": "throat_irritation",
    
    # İdrar ile ilgili eksik semptomlar
    "mesane rahatsızlığı": "bladder_discomfort",
    "mesane ağrısı": "bladder_discomfort",
    "idrarda yanma": "burning_micturition",
    "işerken yanma": "burning_micturition",
    "sürekli işeme hissi": "continuous_feel_of_urine",
    "koyu idrar": "dark_urine",
    "koyu renkli idrar": "dark_urine",
    "kötü kokulu idrar": "foul_smell_of urine",
    "idrar kokusu": "foul_smell_of urine",
    "damla damla işeme": "spotting_ urination",
    "sarı idrar": "yellow_urine",
    
    # Cilt ile ilgili eksik semptomlar
    "sivilce": "blackheads",
    "kara nokta": "blackheads", 
    "kabarcık": "blister",
    "su toplanması": "blister",
    "kırılgan tırnaklar": "brittle_nails",
    "morluk": "bruising",
    "çürük": "bruising",
    "kızarmış gözler": "redness_of_eyes",
    "kırmızı lekeler": "red_spots_over_body",
    "vücutta kırmızı nokta": "red_spots_over_body",
    "burunda yara": "red_sore_around_nose",
    "burun etrafı kızarık": "red_sore_around_nose",
    "gümüşi toz": "silver_like_dusting",
    "pullu görünüm": "silver_like_dusting",
    "şişmiş damarlar": "swollen_blood_vessels",
    "damar çıkıntısı": "prominent_veins_on_calf",
    "sarı kabuk": "yellow_crust_ooze",
    
    # Göz ile ilgili eksik semptomlar  
    "gözlerden yaş": "watering_from_eyes",
    "göz sulanması": "watering_from_eyes",
    "görme bozukluğu": "visual_disturbances",
    "göz sarılığı": "yellowing_of_eyes",
    "göz rengi değişimi": "yellowing_of_eyes",
    
    # Nörolojik ve hareket ile ilgili semptomlar
    "bilinç kaybı": "altered_sensorium",
    "bayılma": "coma",
    "koma": "coma",
    "denge kaybı": "loss_of_balance",
    "dengesizlik": "loss_of_balance",
    "koku alamama": "loss_of_smell",
    "kokusuzluk": "loss_of_smell",
    "hareket zorluğu": "movement_stiffness",
    "katılık": "movement_stiffness",
    "sallantılı yürüyüş": "unsteadiness",
    "yalpalama": "unsteadiness",
    "ağırlalı konuşma": "slurred_speech",
    "konuşma bozukluğu": "slurred_speech",
    "dönen hareket": "spinning_movements",
    "döndüğünü hissetme": "spinning_movements",
    "ağrılı yürüme": "painful_walking",
    "yürürken ağrı": "painful_walking",
    
    # Genel vücut semptomları
    "susuzluk": "dehydration",
    "su kaybı": "dehydration",
    "huzursuzluk": "restlessness",
    "sabırsızlık": "restlessness",
    "uyuşukluk": "lethargy",
    "tembellik": "lethargy",
    "konsantrasyon kaybı": "lack_of_concentration",
    "dikkat dağınıklığı": "lack_of_concentration",
    "ruh hali değişimi": "mood_swings",
    "sinirlilik": "irritability",
    
    # Gastrointestinal semptomlar
    "mide ekşiliği": "acidity",
    "reflü": "acidity",
    "hazımsızlık": "indigestion",
    "sindirim sorunu": "indigestion",
    "kramp": "cramps",
    "kasılma": "cramps",
    "karın şişkinliği": "distention_of_abdomen",
    "şişkinlik": "distention_of_abdomen",
    "gaz çıkartma": "passage_of_gases",
    "gaz sorunu": "passage_of_gases",
    "boğazda leke": "patches_in_throat",
    "mide kanaması": "stomach_bleeding",
    "kanlı dışkı": "bloody_stool",
    "kaka kanaması": "bloody_stool",
    "makatta kaşıntı": "irritation_in_anus",
    "anüs kaşıntısı": "irritation_in_anus",
    "dilde yara": "ulcers_on_tongue",
    
    # Kan ve balgam
    "kanlı balgam": "blood_in_sputum",
    "öksürürken kan": "blood_in_sputum", 
    "mukozlu balgam": "mucoid_sputum",
    "paslı balgam": "rusty_sputum",
    "pas rengi balgam": "rusty_sputum",
    
    # Organ ve şişlik semptomları
    "akut karaciğer yetmezliği": "acute_liver_failure",
    "tiroid büyümesi": "enlarged_thyroid",
    "guatr": "enlarged_thyroid",
    "sıvı birikim": "fluid_overload",
    "ödem": "fluid_overload",
    "şişmiş yüz": "puffy_face_and_eyes",
    "göz altı şişlik": "puffy_face_and_eyes",
    "çukur göz": "sunken_eyes",
    "çökmüş göz": "sunken_eyes",
    
    # Kalan eksik semptomlar
    "adet düzensizliği": "abnormal_menstruation",
    "regl düzensizliği": "abnormal_menstruation",
    "dudak kuruma": "drying_and_tingling_lips",
    "dudak karıncalanma": "drying_and_tingling_lips",
    "iltihaplı tırnaklar": "inflammatory_nails",
    "iç kaşıntı": "internal_itching",
    "düzensiz şeker": "irregular_sugar_level",
    "şeker oynaması": "irregular_sugar_level",
    "huzursuzluk": "malaise",
    "genel rahatsızlık": "malaise",
    "hafif ateş": "mild_fever",
    "düşük ateş": "mild_fever",
    "kas erimesi": "muscle_wasting",
    "kas kaybı": "muscle_wasting",
    "kas güçsüzlüğü": "muscle_weakness",
    "şişman": "obesity",
    "kilolu": "obesity",
    "iltihaplı sivilce": "pus_filled_pimples",
    "çiban": "pus_filled_pimples",
    "titrek hareket": "shivering",
    "titriyor": "shivering",
    "şişmiş lenf": "swelled_lymph_nodes",
    "lenf bezleri": "swelled_lymph_nodes",
    "eklem şişliği": "swelling_joints",
    "şişmiş bacaklar": "swollen_legs",
    "bacak şişliği": "swollen_legs",
    "karın şişliği": "swelling_of_stomach",
    "şişmiş uzuvlar": "swollen_extremeties",
    "uzuv şişliği": "swollen_extremeties",
    "sert boyun": "stiff_neck",
    "boyun tutulması": "stiff_neck",
    "uzuv güçsüzlüğü": "weakness_in_limbs",
    "kol bacak güçsüzlüğü": "weakness_in_limbs",
    "vücudun bir tarafı güçsüz": "weakness_of_one_body_side",
    "yarı felç": "weakness_of_one_body_side",
    
    # Risk faktörleri
    "aile geçmişi": "family_history",
    "alkol kullanım geçmişi": "history_of_alcohol_consumption",
    "kan transfüzyonu": "receiving_blood_transfusion",
    "steril olmayan enjeksiyon": "receiving_unsterile_injections",
    "evlilik dışı ilişki": "extra_marital_contacts",
    "zehirli görünüm": "toxic_look_(typhos)",
    
    # Son eksik semptomlar
    "hızlı kalp atışı": "fast_heart_rate",
    "kalp çarpıntısı hızlı": "fast_heart_rate", 
    "hızlı nabız": "fast_heart_rate",
    "yara izi": "scurring",
    "skar": "scurring",
    "iz": "scurring",
    
    # Test metninden çıkarılan spesifik ifadeler
    "işerken yanıyor": "burning_micturition",
    "işerken ağrıyor": "burning_micturition",
    "yanıyor ve ağrıyor": "burning_micturition",
    "sürekli tuvalete gitme hissim": "continuous_feel_of_urine",
    "tuvalete gitme hissim var": "continuous_feel_of_urine", 
    "çok az işiyorum": "spotting_ urination",
    "az işiyorum": "spotting_ urination",
    "idrarım bulanık": "foul_smell_of urine",
    "kötü kokuyor": "foul_smell_of urine",
        "bulanık ve kötü kokuyor": "foul_smell_of urine",
        
        # En kritik varyasyonlar - doğal konuşma ifadeleri
        "sırtım ağrıyor": "back_pain",
        "belim ağrıyor": "back_pain",
        "karnım ağrıyor": "abdominal_pain",
        "midem ağrıyor": "abdominal_pain",
        "başım ağrıyor": "headache",
        "göğsüm ağrıyor": "chest_pain",
        "boğazım ağrıyor": "throat_irritation",
        
        "yorgunum": "fatigue",
        "halsizim": "fatigue",
        "enerjim yok": "fatigue",
        "bitkinim": "fatigue",
        
        "başım dönüyor": "dizziness",
        "nefes alamıyorum": "breathlessness",
        "öksürüyorum": "cough",
        "ateşim var": "high_fever",
        "kusuyorum": "vomiting",
        "bulantım geliyor": "nausea",
        
        "kaşınıyor": "itching",
        "kaşıyorum": "itching",
        "gözlerim sulanıyor": "watering_from_eyes",
        "burnum akıyor": "runny_nose",
}# Ensure fixes applied even if earlier dictionary persists
try:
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
        "sık sık işiyorum": "polyuria",
        "sık işiyorum": "polyuria",
        "çok işiyorum": "polyuria",
        "sürekli işeme": "polyuria",
        "sık tuvalete çıkma": "polyuria",
        "bulanık görme": "blurred_and_distorted_vision",
        "bulanık ve bozuk görme": "blurred_and_distorted_vision",
        "görmede bulanıklık": "blurred_and_distorted_vision",
        "aşırı acıkma": "excessive_hunger",
        "aşırı açım": "excessive_hunger",
        "çok acıkıyorum": "excessive_hunger",
        "sürekli açım": "excessive_hunger",
        "aşırı açlık": "excessive_hunger",
        "çok açlık hissediyorum": "excessive_hunger",
        "iştah artışı": "increased_appetite",
        "iştahım arttı": "increased_appetite",
        # Yeni eklenen tüm semptomlar
        "sırt ağrısı": "back_pain",
        "bel ağrısı": "back_pain",
        "karın ağrısı": "belly_pain",
        "göbek ağrısı": "belly_pain", 
        "kalça ağrısı": "hip_joint_pain",
        "diz ağrısı": "knee_pain",
        "boyun ağrısı": "neck_pain",
        "mide ağrısı": "stomach_pain",
        "midem çok ağrıyor": "stomach_pain",
        
        # Gastroenteritis spesifik varyasyonlar
        "bulantım var": "nausea",
        "ishal oldum": "diarrhoea", 
        "karınımda kramplar": "cramps",
        "karında kramplar": "cramps", 
        "kramplar hissediyorum": "cramps",
        "çok susadım": "dehydration",
        "susuzluk hissediyorum": "dehydration",
        "bitkinim": "fatigue",
        "bitkindim": "fatigue",
        "sinüs basıncı": "sinus_pressure",
        "boğaz tahriş": "throat_irritation",
        "mesane rahatsızlığı": "bladder_discomfort",
        "idrarda yanma": "burning_micturition",
        "sürekli işeme hissi": "continuous_feel_of_urine",
        "koyu idrar": "dark_urine",
        "kötü kokulu idrar": "foul_smell_of urine",
        "sarı idrar": "yellow_urine",
        "sivilce": "blackheads",
        "kabarcık": "blister",
        "kırılgan tırnaklar": "brittle_nails",
        "morluk": "bruising",
        "kırmızı lekeler": "red_spots_over_body",
        "gözlerden yaş": "watering_from_eyes",
        "görme bozukluğu": "visual_disturbances",
        "göz sarılığı": "yellowing_of_eyes",
        "bilinç kaybı": "altered_sensorium",
        "koma": "coma",
        "denge kaybı": "loss_of_balance",
        "koku alamama": "loss_of_smell",
        "hareket zorluğu": "movement_stiffness",
        "sallantılı yürüyüş": "unsteadiness",
        "susuzluk": "dehydration",
        "huzursuzluk": "restlessness",
        "uyuşukluk": "lethargy",
        "mide ekşiliği": "acidity",
        "hazımsızlık": "indigestion",
        "kramp": "cramps",
        "karın şişkinliği": "distention_of_abdomen",
        "kanlı balgam": "blood_in_sputum",
        "akut karaciğer yetmezliği": "acute_liver_failure",
        "şişmiş yüz": "puffy_face_and_eyes",
        
        # Son eksik semptomlar
        "hızlı kalp atışı": "fast_heart_rate",
        "kalp çarpıntısı hızlı": "fast_heart_rate", 
        "hızlı nabız": "fast_heart_rate",
        "yara izi": "scurring",
        "skar": "scurring",
        "iz": "scurring",
        
        # Test metninden çıkarılan spesifik ifadeler
        "işerken yanıyor": "burning_micturition",
        "işerken ağrıyor": "burning_micturition",
        "yanıyor ve ağrıyor": "burning_micturition",
        "sürekli tuvalete gitme hissim": "continuous_feel_of_urine",
        "tuvalete gitme hissim var": "continuous_feel_of_urine", 
        "çok az işiyorum": "spotting_ urination",
        "az işiyorum": "spotting_ urination",
        "idrarım bulanık": "foul_smell_of urine",
        "kötü kokuyor": "foul_smell_of urine",
        "bulanık ve kötü kokuyor": "foul_smell_of urine",
        
        # Kilo verme varyasyonları
        "kilo kaybı": "weight_loss",
        "kilo verme": "weight_loss",
        "kilo vermek": "weight_loss", 
        "zayıflama": "weight_loss",
        "zayıfladım": "weight_loss",
        "ağırlık kaybı": "weight_loss",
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
    "foul_smell_of urine": "kötü kokulu idrar",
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
    "runny": "akıntılı", "nose": "burun", "smell": "koku", "back": "sırt",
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
                    # Fuzzy sadece tek kelime için ve yüksek eşik ile
                    if n == 1 and len(ngram) >= 4 and fuzz.ratio(ngram, tr_norm) >= 95:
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

    # 6) Diabetes odaklı ipuçları
    if "idrar" in norm and ("sık" in norm or "gece" in norm or "çok" in norm):
        found.add("polyuria")
    if "bulanık gör" in norm or "görmede bulanıklık" in norm or "bulanık ve bozuk gör" in norm:
        found.add("blurred_and_distorted_vision")
    if "aşırı acık" in norm:
        found.add("excessive_hunger")
    if "iştah art" in norm or "iştahım artt" in norm:
        found.add("increased_appetite")

    # 6b) UTI odaklı ipuçları
    if "idrar" in norm and "yanma" in norm:
        found.add("burning_micturition")
    if "mesane" in norm and ("rahats" in norm or "ağr" in norm or "bask" in norm):
        found.add("bladder_discomfort")
    if (("kötü" in norm and "koku" in norm and "idrar" in norm) or "kötü kokulu idrar" in norm):
        found.add("foul_smell_of urine")
    if "sürekli" in norm and ("idrar" in norm or "idrara" in norm) and ("hissi" in norm or "hiss" in norm):
        found.add("continuous_feel_of_urine")

    # 6c) Jaundice / Hepatik ipuçları (sararma + koyu idrar)
    if ("sararm" in norm or "sarılık" in norm) and ("cilt" in norm or "cild" in norm or "göz" in norm):
        found.add("yellowish_skin")
    if ("koyu" in norm or "koyulaş" in norm) and "idrar" in norm:
        found.add("dark_urine")
    if ("göz" in norm and "sararm" in norm) or "gözlerde sararma" in norm or "göz aklarında sararma" in norm:
        found.add("yellowish_skin")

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

# Kullanıcıdan serbest Türkçe metin al
user_text = input("Şikayetinizi Türkçe yazınız: ").lower()
user_symptoms = extract_symptoms_from_text(user_text)

# --- Dinamik takip soruları için ayarlar ---
CONFIDENCE_THRESHOLD = 0.55  # yeterli güven eşiği (ham veya hibrit için)
MIN_INPUT_CONFIDENCE = 0.10  # çok düşük ise metni yeniden iste
MAX_FOLLOWUP_QUESTIONS = 5   # en fazla sorulacak ek soru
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

# Takip soru döngüsü
for q_idx in range(MAX_FOLLOWUP_QUESTIONS):
    probs, _tmp_df = _compute_probs(user_symptoms)
    # Hibrit skor ve gösterim
    _print_top_probs(probs, k=5)
    _print_top_hybrid(user_symptoms, probs, k=5)
    # Hangi skor ile karar verilecek?
    if USE_HYBRID_SCORE:
        hybrid_sorted = _hybrid_scores(user_symptoms, probs)
        top_prob_effective = hybrid_sorted[0][3]  # hibrit
    else:
        top_prob_effective = np.max(probs)
    # Çok düşük güven: anlamsız/metin yetersiz olabilir -> yeniden giriş iste
    if q_idx == 0 and top_prob_effective < MIN_INPUT_CONFIDENCE:
        print("Girdi anlaşılır değil veya çok belirsiz. Lütfen şikayetinizi daha net ve semptom odaklı tekrar yazınız (örn: 'yüksek ateş ve öksürük', 'sık idrara çıkma ve yanma').")
        sys.exit(0)
    print(f"Karar skoru ({'hibrit' if USE_HYBRID_SCORE else 'proba'}): {top_prob_effective:.2f} (eşik {CONFIDENCE_THRESHOLD:.2f})")
    if top_prob_effective >= CONFIDENCE_THRESHOLD:
        print("Güven eşiği aşıldı, ek soru sorulmadı.")
        break
    # Bilgi kazancına göre semptom seç
    follow_sym = _info_gain_best_symptom(user_symptoms, probs)
    if not follow_sym:
        print("Bilgi kazancı yüksek yeni semptom yok, döngü sonlandı.")
        break
    if follow_sym in asked_symptoms:
        # yedek olarak önceki yöntem
        follow_sym = _select_followup_symptom([hs[0] for hs in _hybrid_scores(user_symptoms, probs)[:TOP_DISEASES_FOR_QUESTIONS]], user_symptoms)
        if not follow_sym or follow_sym in asked_symptoms:
            print("Yeni sorulabilir semptom bulunamadı.")
            break
    asked_symptoms.add(follow_sym)
    tr_q = _symptom_to_tr(follow_sym)
    ans = input(f"{q_idx+1}. '{tr_q}' var mı? (e/h): ").strip().lower()
    if ans.startswith('e') or ans == 'y':
        user_symptoms.append(follow_sym)
        try:
            print(f"Eklendi: {tr_q}")
        except Exception:
            print(f"Eklendi: {follow_sym}")
    else:
        try:
            print(f"İşaretlenmedi: {tr_q}")
        except Exception:
            print(f"İşaretlenmedi: {follow_sym}")
    new_probs, _ = _compute_probs(user_symptoms)
    print("Cevap sonrası güncel durum:")
    _print_top_probs(new_probs, k=5)
    _print_top_hybrid(user_symptoms, new_probs, k=5)

# Nihai vektörü oluştur (takip sonrası)
user_vec = [1 if s in user_symptoms else 0 for s in all_symptoms]
user_df = pd.DataFrame([user_vec], columns=all_symptoms)

# Tahmin yap
pred = model.predict(user_df)
pred_label = le.inverse_transform(pred)[0]

# Semptom overlap skoru (diagnostic destek)
user_sym_set = set(user_symptoms)
score_list = []
for dis, sset in disease_symptom_sets.items():
    if not sset:
        continue
    overlap = len(user_sym_set & sset)
    score = overlap / len(sset)
    if overlap:
        score_list.append((dis, overlap, score))
score_list.sort(key=lambda x: (x[2], x[1]), reverse=True)
if score_list:
    alt_top = ", ".join([f"{_disease_to_tr(d)}:{ov}/{len(disease_symptom_sets[d])}" for d, ov, _ in score_list[:5]])
    print("Semptom örtüşme (ilk 5):", alt_top)

# Diabetes çekirdek kümesi güçlü ise Jaundice yerine Diabetes'i tercih et
diabetes_core = {"polyuria", "weight_loss", "increased_appetite", "excessive_hunger", "blurred_and_distorted_vision"}
if len(diabetes_core & user_sym_set) >= 3:
    if pred_label == "Jaundice" and "Diabetes " in set(le.classes_):
        pred_label = "Diabetes "
        print("Not: Diabetes çekirdek semptom kümesi baskın; Jaundice yerine Diabetes seçildi.")

# Olasılıkları ve ilk 3 sonucu yazdır
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(user_df)[0]
    top_idx = np.argsort(probs)[::-1][:3]
    top3 = [(le.inverse_transform([model.classes_[i]])[0] if hasattr(model, "classes_") else le.inverse_transform([i])[0], float(probs[i])) for i in top_idx]
    print("Olası ilk 3 hastalık:", ", ".join([f"{_disease_to_tr(d)}: {p:.2f}" for d, p in top3]))

    # Migren lehine düzeltme: PPV çıktığında ama migren ipuçları baskınsa
    try:
        norm_text_for_rules = nlp_normalize_text(user_text)
    except Exception:
        norm_text_for_rules = ""
    migraine_cues = [
        "zonklayıcı", "zonklayici", "tek taraf", "tek taraflı", "ışıktan", "isikla", "fotofobi",
        "ışıkla art", "aura", "bulantı", "kusma", "baş ağr", "bas agr"
    ]
    vertigo_cues = ["baş dön", "dönüyo", "dönüyor", "vertigo", "denge"]
    if pred_label in {"Paroxysmal Positional Vertigo", "Paroxysmal positional vertigo", "Paroymsal Positional Vertigo", "Paroymsal positional vertigo", "vertigo paroymsal positional vertigo"}:
        mig_hits = sum(1 for c in migraine_cues if c in norm_text_for_rules)
        vert_hits = sum(1 for c in vertigo_cues if c in norm_text_for_rules)
        if mig_hits >= 2 and vert_hits <= 1 and "Migraine" in set(le.classes_):
            pred_label = "Migraine"
            print("Not: Migren belirtileri baskın, vertigo ipuçları zayıf; sonuç Migren olarak düzeltildi.")

# Psoriasis lehine düzeltme: Psoriasis ipuçları var, ilaç reaksiyonu tipik bulguları yoksa
psoriasis_features = {"skin_peeling", "small_dents_in_nails", "inflammatory_nails", "silver_like_dusting"}
drug_rx_cues = {"stomach_pain", "burning_micturition", "spotting_ urination"}
if pred_label == "Drug Reaction" and any(s in user_symptoms for s in psoriasis_features) and not any(s in user_symptoms for s in drug_rx_cues):
    if "Psoriasis" in set(le.classes_):
        pred_label = "Psoriasis"
        print("Not: Psoriasis bulguları mevcut, ilaç reaksiyonu tipik bulguları yok; sonuç Psoriasis'e düzeltildi.")

# Solunum baskınsa ve GI/kanama yoksa Dengue/Malaria'yı Common Cold'a kaydır
respiratory = {"cough", "throat_pain", "congestion", "runny_nose", "continuous_sneezing"}
gi_or_bleed = {"diarrhoea", "vomiting", "abdominal_pain", "bloody_nose", "nausea", "pain_behind_the_eyes"}
resp_count = len(respiratory.intersection(set(user_symptoms)))
if pred_label in {"Dengue", "Malaria"} and resp_count >= 2 and not any(s in user_symptoms for s in gi_or_bleed):
    if "Common Cold" in set(le.classes_):
        pred_label = "Common Cold"
        print("Not: Solunum semptomları baskın, GI/kanama yok; sonuç Common Cold'a düzeltildi.")
    else:
        print("Uyarı: Solunum semptomları baskın, GI/kanama yok; Dengue/Malaria olasılığı düşüktür.")

# UTI lehine düzeltme: UTI sinyalleri + burning_micturition varsa ve Diabetes tipik üçlüsü yoksa
uti_signals = {"burning_micturition", "bladder_discomfort", "foul_smell_of urine", "continuous_feel_of_urine"}
diabetes_core = {"polyuria", "weight_loss", "increased_appetite", "excessive_hunger"}
if pred_label.startswith("Diabetes") and "burning_micturition" in user_symptoms and len(uti_signals.intersection(user_symptoms)) >= 2:
    # Eğer aynı anda güçlü diabetes core (>=3) yoksa UTI'ye kaydır
    if len(diabetes_core.intersection(user_symptoms)) < 3 and "Urinary tract infection" in set(le.classes_):
        pred_label = "Urinary tract infection"
        print("Not: Yanma + UTI semptomları baskın; sonuç Urinary tract infection'a düzeltildi.")

print("Tahmin edilen hastalık:", _disease_to_tr(pred_label))
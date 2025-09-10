from flask import Flask, request, jsonify, render_template
import os, sys, numpy as np, pandas as pd, re  # ← re eklendi
from dataclasses import dataclass, field
from uuid import uuid4
from typing import Set, Dict
import importlib.util as _ilu
import builtins as _bi 

_DISEASE_TR_OVERRIDES = {
    "Diabetes ": "Diyabet", "Heart attack": "Kalp krizi", "Allergy": "Alerji",
    "Jaundice": "Sarılık", "Drug Reaction": "İlaç reaksiyonu", "Acne": "Akne", 
    "Bronchial Asthma": "Bronşiyal astım", "GERD": "Gastroözofageal reflü",
    "Pneumonia": "Zatürre", "Tuberculosis": "Tüberküloz", "Migraine": "Migren",
    "Varicose veins": "Varis", "Common Cold": "Soğuk algınlığı",
    "Urinary tract infection": "İdrar yolu enfeksiyonu", "Hypertension": "Hipertansiyon",
    "Fungal infection": "Mantar enfeksiyonu", "Chronic cholestasis": "Kronik kolestaz",
    "Peptic ulcer diseae": "Peptik ülser hastalığı", "Gastroenteritis": "Gastroenterit",
    "Bronchitis": "Bronşit", "Cervical spondylosis": "Servikal spondiloz",
    "Malaria": "Sıtma", "Dengue": "Dang humması", "Typhoid": "Tifo",
    "Paralysis (brain hemorrhage)": "Felç (beyin kanaması)", "Psoriasis": "Sedef hastalığı",
    "Arthritis": "Artrit", "Hepatitis A": "Hepatit A", "Hepatitis B": "Hepatit B",
    "Chicken pox": "Su çiçeği", "Hyperthyroidism": "Hipertiroidi", "Hypoglycemia": "Hipoglisemi"
}

_DISEASE_WORD_TR = {
    "heart": "kalp", "attack": "krizi", "drug": "ilaç", "reaction": "reaksiyonu",
    "jaundice": "sarılık", "diabetes": "diyabet", "bronchial": "bronşiyal", 
    "asthma": "astım", "pneumonia": "zatürre", "tuberculosis": "tüberküloz",
    "migraine": "migren", "varicose": "varis", "veins": "damarları",
    "common": "soğuk", "cold": "algınlığı", "urinary": "idrar", "tract": "yolu",
    "infection": "enfeksiyonu", "chronic": "kronik", "peptic": "peptik", "ulcer": "ülser"
}

# Project paths: ensure dataset.csv is at project root and load the user's backup module first
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT_DIR)

# Attempt to import the backup script directly by path
import importlib.util as _ilu
_backup_path = os.path.join(ROOT_DIR, "ProProject", "backups", "train_model_2.py.2025-08-20T-backup.py")
tm = None
try:
     if os.path.exists(_backup_path):
        _spec = _ilu.spec_from_file_location("train_model_backup", _backup_path)
        if _spec and _spec.loader:
            tm = _ilu.module_from_spec(_spec)
            
            # Import sırasında CLI akışını tamamen sustur
            _original_input = getattr(_bi, "input", None)
            _original_print = getattr(_bi, "print", None)
            
            def _silent_input(prompt=""):
                raise KeyboardInterrupt()  # While döngüsünden çık
            
            def _silent_print(*args, **kwargs):
                pass  # Çıktıları sustur
                
            _bi.input = _silent_input
            _bi.print = _silent_print
            
            try:
                _spec.loader.exec_module(tm)
            except KeyboardInterrupt:
                pass  # Beklenen durum - CLI döngüsü kırıldı
            finally:
                # Eski fonksiyonları geri yükle
                if _original_input is not None:
                    _bi.input = _original_input
                if _original_print is not None:
                    _bi.print = _original_print
except Exception as e:
    print(f"Backup import edilemedi, normal modüle geçiş yapılıyor: {e}")
    tm = None


# Fallback to the standard module if backup import fails
if tm is None:
    try:
        from ProProject import train_model_2 as tm  # prefer module within ProProject
    except Exception:
        # Fallback: allow import if running without package context
        sys.path.append(os.path.join(ROOT_DIR, "ProProject"))
        import train_model_2 as tm  # type: ignore  # reuse existing model, extractor, and mappings

# Config from your model script
USE_HYBRID_SCORE = getattr(tm, 'USE_HYBRID_SCORE', True)
CONFIDENCE_THRESHOLD = float(getattr(tm, 'CONFIDENCE_THRESHOLD', 0.55))
MIN_INPUT_CONFIDENCE = float(getattr(tm, 'MIN_INPUT_CONFIDENCE', 0.05))
TOP_DISEASES_FOR_QUESTIONS = int(getattr(tm, 'TOP_DISEASES_FOR_QUESTIONS', 3))
NON_INFORMATIVE_SYMPTOMS = set(getattr(tm, 'NON_INFORMATIVE_SYMPTOMS', {"fatigue","headache","nausea","fever","cough","vomiting","chills"}))
MAX_FOLLOWUP_QUESTIONS = int(getattr(tm, 'MAX_FOLLOWUP_QUESTIONS', 7))

# Ensure rarity stats exist (for hybrid score)
if not hasattr(tm, 'symptom_document_freq') or not isinstance(getattr(tm, 'symptom_document_freq'), dict):
    sdf = {}
    for dis, sset in getattr(tm, 'disease_symptom_sets', {}).items():
        for s in sset:
            sdf[s] = sdf.get(s, 0) + 1
    tm.symptom_document_freq = sdf
    # ... existing code ...
    tm.TOTAL_DISEASES = len(getattr(tm, 'disease_symptom_sets', {}))

# Precaution data loading and translation
_PRECAUTION_TR = {
    'stop irritation': 'Tahrişi durdurun', 'consult nearest hospital': 'En yakın hastaneye danışın', 
    'stop taking drug': 'İlacı almayı bırakın', 'follow up': 'Takip edin', 'avoid oily food': 'Yağlı yiyeceklerden kaçının',
    'avoid non veg food': 'Vejetaryen olmayan yiyeceklerden kaçının', 'keep mosquitos out': 'Sivrisinekleri uzak tutun',
    'apply calamine': 'Kalamin uygulayın', 'cover area with bandage': 'Bölgeyi bandajla kapatın',
    'use ice to compress itching': 'Kaşıntıyı bastırmak için buz kullanın', 'reduce stress': 'Stresi azaltın',
    'exercise': 'Egzersiz yapın', 'eat healthy': 'Sağlıklı beslenin', 'get proper sleep': 'Yeterli uyuyun',
    'wash hands with warm soapy water': 'Ellerinizi ılık sabunlu suyla yıkayın', 'stop bleeding using pressure': 'Basınç uygulayarak kanamayı durdurun',
    'consult doctor': 'Doktora danışın', 'salt baths': 'Tuz banyoları yapın', 'avoid fatty spicy food': 'Yağlı ve baharatlı yiyeceklerden kaçının',
    'avoid lying down after eating': 'Yemekten sonra uzanmaktan kaçının', 'maintain healthy weight': 'Sağlıklı kilonuzu koruyun',
    'cold baths': 'Soğuk banyolar yapın', 'anti itch medicine': 'Kaşıntı önleyici ilaç kullanın', 'wash hands through': 'Ellerinizi iyice yıkayın',
    'medication': 'İlaç tedavisi', 'acetaminophen': 'Asetaminofen kullanın', 'lie down': 'Uzanın',
    'avoid sudden change in body': 'Vücutta ani değişikliklerden kaçının', 'avoid abrupt head movment': 'Ani baş hareketlerinden kaçının',
    'relax': 'Rahatlayın', 'lie down on side': 'Yan tarafınıza uzanın', 'check in pulse': 'Nabzınızı kontrol edin',
    'drink sugary drinks': 'Şekerli içecekler için', 'bath twice': 'Günde iki kez banyo yapın', 'drink plenty of water': 'Bol su için',
    'avoid too many products': 'Çok fazla ürün kullanmaktan kaçının', 'have balanced diet': 'Dengeli beslenin',
    'soak affected area in warm water': 'Etkilenen bölgeyi ılık suda bekletin', 'use antibiotics': 'Antibiyotik kullanın',
    'remove scabs with wet compressed cloth': 'Kabukları ıslak bezle temizleyin', 'meditation': 'Meditasyon yapın',
    'consume probiotic food': 'Probiyotik gıdalar tüketin', 'eliminate milk': 'Sütü kesin', 'limit alcohol': 'Alkolü sınırlayın',
    'consume witch hazel': 'Cadı fındığı tüketin', 'warm bath with epsom salt': 'Epsom tuzu ile sıcak banyo yapın',
    'consume alovera juice': 'Aloevera suyu tüketin', 'drink vitamin c rich drinks': 'C vitamini açısından zengin içecekler için',
    'take vapour': 'Buhar banyosu yapın', 'avoid cold food': 'Soğuk yiyeceklerden kaçının', 'keep fever in check': 'Ateşinizi kontrol altında tutun',
    'use neem in bathing': 'Banyoda neem kullanın', 'consume neem leaves': 'Neem yaprakları tüketin',
    'take vaccine': 'Aşı olun', 'avoid public places': 'Halka açık yerlerden kaçının', 'use heating pad or cold pack': 'Isıtma yastığı veya soğuk paket kullanın',
    'take otc pain reliver': 'Reçetesiz satılan ağrı kesici alın', 'massage': 'Masaj yapın', 'use lemon balm': 'Limon balsamı kullanın',
    'take radioactive iodine treatment': 'Radyoaktif iyot tedavisi alın', 'increase vitamin c intake': 'C vitamini alımını artırın',
    'drink cranberry juice': 'Kızılcık suyu için', 'take probiotics': 'Probiyotik alın',
    'lie down flat and raise the leg high': 'Düz uzanın ve bacağınızı yukarı kaldırın', 'use oinments': 'Merhem kullanın',
    'use vein compression': 'Varis çorabı kullanın', 'dont stand still for long': 'Uzun süre ayakta durmayın',
    'avoid open cuts': 'Açık kesiklerden kaçının', 'wear ppe if possible': 'Mümkünse kişisel koruyucu ekipman giyin',
    'eat high calorie vegitables': 'Yüksek kalorili sebzeler yiyin', 'antiboitic therapy': 'Antibiyotik tedavisi',
    'vaccination': 'Aşılama', 'use detol or neem in bathing water': 'Banyo suyunda detol veya neem kullanın',
    'keep infected area dry': 'Enfekte bölgeyi kuru tutun', 'use clean cloths': 'Temiz giysiler kullanın',
    'use poloroid glasses in sun': 'Güneşte polaroid gözlük kullanın', 'switch to loose cloothing': 'Bol giysiler giyin',
    'take deep breaths': 'Derin nefes alın', 'get away from trigger': 'Tetikleyiciden uzaklaşın', 'seek help': 'Yardım isteyin',
    'stop alcohol consumption': 'Alkol tüketimini durdurun', 'rest': 'Dinlenin', 'consume milk thistle': 'Deve dikeni tüketin',
    'eat fruits and high fiberous food': 'Meyve ve lifli gıdalar yiyin', 'drink papaya leaf juice': 'Papaya yaprağı suyu için',
    'keep hydrated': 'Sıvı alımını sağlayın', 'call ambulance': 'Ambulans çağırın', 'chew or swallow asprin': 'Aspirin çiğneyin veya yutun',
    'keep calm': 'Sakin olun', 'use hot and cold therapy': 'Sıcak ve soğuk terapi kullanın', 'try acupuncture': 'Akupunktur deneyin',
    'stop eating solid food for while': 'Bir süre katı yiyecek yemeyi bırakın', 'try taking small sips of water': 'Küçük yudumlarla su içmeyi deneyin',
    'ease back into eating': 'Yavaş yavaş yemeye başlayın', 'cover mouth': 'Ağzınızı kapatın'
}

_disease_precautions = {}
try:
    # Use the correct path for the precaution file
    precaution_df = pd.read_csv(os.path.join(ROOT_DIR, "ProProject", "Disease precaution.csv"))
    for _, row in precaution_df.iterrows():
        disease = row['Disease']
        precautions = [row[f'Precaution_{i}'] for i in range(1, 5) if pd.notna(row[f'Precaution_{i}'])]
        _disease_precautions[disease] = precautions
except Exception as e:
    print(f"Önlem dosyası okunamadı: {e}")

def get_precautions_tr(disease_en):
    """Verilen İngilizce hastalık adı için çevrilmiş önlemleri alır."""
    precautions_en = _disease_precautions.get(disease_en, [])
    # Önlemleri çevir, çeviri yoksa orijinalini (küçük harfe çevirip boşlukları temizleyerek) kullan
    return [_PRECAUTION_TR.get(p.strip().lower(), p) for p in precautions_en]

# ... existing code ...


def _compute(user_symptoms):
    vec = [1 if s in user_symptoms else 0 for s in tm.all_symptoms]
    df_vec = pd.DataFrame([vec], columns=tm.all_symptoms)
    return tm.model.predict_proba(df_vec)[0]


def _confidence(user_symptoms, probs):
    if USE_HYBRID_SCORE and hasattr(tm, '_hybrid_scores'):
        try:
            rows = tm._hybrid_scores(user_symptoms, probs)
            return float(rows[0][3]) if rows else 0.0
        except Exception:
            pass
    return float(np.max(probs))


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

def _symptom_to_tr(code: str) -> str:
    # Backup'taki hazır haritayı kullan
    if hasattr(tm, 'FULL_EN_TO_TR_MAP'):
        return tm.FULL_EN_TO_TR_MAP.get(code, code.replace('_', ' '))
    return code.replace('_', ' ')


def _entropy(p_vec: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p_vec, eps, 1.0)
    return float(-np.sum(p * np.log(p)))


def _top_diseases_tr_with_probs(probs: np.ndarray, k: int = 5):
    idx = np.argsort(probs)[::-1][:k]
    out = []
    for i in idx:
        label_en = tm.le.inverse_transform([i])[0]
        out.append({
            "name_en": label_en,
            "name": _disease_to_tr(label_en), 
            "prob": float(probs[i])
        })
    return out

def _top_diseases_tr(probs: np.ndarray, k: int = 5):
    idx = np.argsort(probs)[::-1][:k]
    out = []
    for i in idx:
        label = tm.le.inverse_transform([i])[0]  # ← DÜZELTİLDİ: tm.model.classes_[i] → i
        out.append(_disease_to_tr(label))
    return out

def _info_gain_best_symptom(user_syms: Set[str], probs: np.ndarray, asked: Set[str]):
    disease_list = [tm.le.inverse_transform([c])[0] for c in tm.model.classes_]
    top_idx = np.argsort(probs)[::-1][:TOP_DISEASES_FOR_QUESTIONS]
    candidate_diseases = [disease_list[i] for i in top_idx]
    sub = probs[top_idx]
    if sub.sum() <= 0:
        return None
    sub = sub / sub.sum()
    H_before = _entropy(sub)
    sym_candidates: Set[str] = set()
    for d in candidate_diseases:
        dset = tm.disease_symptom_sets.get(d, set())
        sym_candidates |= (dset - user_syms - asked)
    if not sym_candidates:
        return None
    best_sym = None
    best_ig = 0.0
    dis_prob = {candidate_diseases[i]: sub[i] for i in range(len(candidate_diseases))}
    for s in sym_candidates:
        p_s1 = sum(dis_prob[d] for d in candidate_diseases if s in tm.disease_symptom_sets.get(d, set()))
        p_s0 = 1 - p_s1
        if p_s1 < 0.05 or p_s0 < 0.05:
            continue
        pd_s1 = np.array([dis_prob[d] if s in tm.disease_symptom_sets.get(d, set()) else 0.0 for d in candidate_diseases], dtype=float)
        if pd_s1.sum() == 0:
            continue
        pd_s1 /= pd_s1.sum()
        pd_s0 = np.array([dis_prob[d] if s not in tm.disease_symptom_sets.get(d, set()) else 0.0 for d in candidate_diseases], dtype=float)
        if pd_s0.sum() == 0:
            continue
        pd_s0 /= pd_s0.sum()
        H_after = p_s1 * _entropy(pd_s1) + p_s0 * _entropy(pd_s0)
        ig = H_before - H_after
        if ig > best_ig:
            best_ig = ig
            best_sym = s
    if best_sym is None:
        for d in candidate_diseases:
            missing = tm.disease_symptom_sets.get(d, set()) - user_syms - asked
            for s in missing:
                if s not in NON_INFORMATIVE_SYMPTOMS:
                    return s
        return None
    return best_sym


@dataclass
class SessionState:
    user_symptoms: Set[str] = field(default_factory=set)
    asked_symptoms: Set[str] = field(default_factory=set)
    last_question: str | None = None
    steps: int = 0

SESSIONS: Dict[str, SessionState] = {}

app = Flask(__name__)

@app.get("/")
def index():
    return render_template('index.html')


@app.post("/session/start")
def session_start():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text") or ""
    syms = tm.extract_symptoms_from_text(text)
    state = SessionState(user_symptoms=set(syms))
    sid = uuid4().hex
    SESSIONS[sid] = state
    # First step
    user_syms_list = list(state.user_symptoms)
    probs = _compute(user_syms_list)
    conf = _confidence(user_syms_list, probs)
    low_input = conf < MIN_INPUT_CONFIDENCE
    
    # Hastalık listesini yüzdeler ile birlikte döndür
    disease_probs = [] if low_input else _top_diseases_tr_with_probs(probs, 5)
    prediction = None
    
    # Min güven altındaysa hiç soru sorma, direkt bitir
    if low_input:
        return jsonify(dict(
            sessionId=sid, 
            diseaseProbs=disease_probs, 
            extractedSymptoms=[_symptom_to_tr(s) for s in syms], 
            prediction=prediction,
            question=None, 
            done=True, 
            confidence=conf, 
            minConfidence=MIN_INPUT_CONFIDENCE, 
            lowInput=bool(low_input)
        ))
    
    if conf >= CONFIDENCE_THRESHOLD:
        # En yüksek olasılıklı hastalığı tahmin olarak belirle
        prediction = disease_probs[0]["name"] if disease_probs else None
        prediction_en = disease_probs[0]["name_en"] if disease_probs else None
        precautions = get_precautions_tr(prediction_en) if prediction_en else []
        return jsonify(dict(
            sessionId=sid, 
            diseaseProbs=disease_probs, 
            extractedSymptoms=[_symptom_to_tr(s) for s in syms], 
            prediction=prediction,
            precautions=precautions,
            question=None, 
            done=True, 
            confidence=conf, 
            minConfidence=MIN_INPUT_CONFIDENCE, 
            lowInput=bool(low_input)
        ))
    
    # Next question by info gain
    sym = _info_gain_best_symptom(state.user_symptoms, probs, state.asked_symptoms)
    if not sym:
        prediction = disease_probs[0]["name"] if disease_probs else None
        prediction_en = disease_probs[0]["name_en"] if disease_probs else None
        precautions = get_precautions_tr(prediction_en) if prediction_en else []
        return jsonify(dict(
            sessionId=sid, 
            diseaseProbs=disease_probs, 
            extractedSymptoms=[_symptom_to_tr(s) for s in syms], 
            prediction=prediction,
            precautions=precautions,
            question=None, 
            done=True, 
            confidence=conf, 
            minConfidence=MIN_INPUT_CONFIDENCE, 
            lowInput=bool(low_input)
        ))
    
    state.last_question = sym
    tr_q = _symptom_to_tr(sym)
    return jsonify(dict(
        sessionId=sid, 
        diseaseProbs=disease_probs, 
        extractedSymptoms=[_symptom_to_tr(s) for s in syms], 
        prediction=prediction,
        question=f"'{tr_q}' var mı?", 
        done=False, 
        confidence=conf, 
        minConfidence=MIN_INPUT_CONFIDENCE, 
        lowInput=bool(low_input)
    ))


@app.post("/session/answer")
def session_answer():
    data = request.get_json(force=True, silent=True) or {}
    sid = data.get("sessionId")
    yes = bool(data.get("yes"))
    state = SESSIONS.get(sid)
    if not state:
        return jsonify({"detail": "Oturum bulunamadı veya süresi doldu."}), 404
    if not state.last_question:
        user_syms_list = list(state.user_symptoms)
        probs = _compute(user_syms_list)
        conf = _confidence(user_syms_list, probs)
        disease_probs = _top_diseases_tr_with_probs(probs, 5)
        prediction = disease_probs[0]["name"] if disease_probs and conf >= CONFIDENCE_THRESHOLD else None
        prediction_en = disease_probs[0]["name_en"] if disease_probs and conf >= CONFIDENCE_THRESHOLD else None
        precautions = get_precautions_tr(prediction_en) if prediction_en else []
        return jsonify(dict(
            diseaseProbs=disease_probs, 
            extractedSymptoms=[_symptom_to_tr(s) for s in state.user_symptoms], 
            prediction=prediction,
            precautions=precautions,
            question=None, 
            done=(conf >= CONFIDENCE_THRESHOLD), 
            confidence=conf, 
            minConfidence=MIN_INPUT_CONFIDENCE
        ))
    
    sym = state.last_question
    state.asked_symptoms.add(sym)
    if yes:
        state.user_symptoms.add(sym)
    state.steps += 1
    state.last_question = None
    
    user_syms_list = list(state.user_symptoms)
    probs = _compute(user_syms_list)
    conf = _confidence(user_syms_list, probs)
    disease_probs = _top_diseases_tr_with_probs(probs, 5)
    
    max_questions_reached = state.steps >= MAX_FOLLOWUP_QUESTIONS
    prediction = None
    
    if conf >= CONFIDENCE_THRESHOLD or max_questions_reached:
        prediction = disease_probs[0]["name"] if disease_probs else None
        prediction_en = disease_probs[0]["name_en"] if disease_probs else None
        precautions = get_precautions_tr(prediction_en) if prediction_en else []
        return jsonify(dict(
            diseaseProbs=disease_probs, 
            extractedSymptoms=[_symptom_to_tr(s) for s in state.user_symptoms], 
            prediction=prediction,
            precautions=precautions,
            question=None, 
            done=True, 
            confidence=conf, 
            minConfidence=MIN_INPUT_CONFIDENCE,
            maxQuestionsReached=max_questions_reached
        ))
    
    next_sym = _info_gain_best_symptom(state.user_symptoms, probs, state.asked_symptoms)
    if not next_sym:
        prediction = disease_probs[0]["name"] if disease_probs else None
        prediction_en = disease_probs[0]["name_en"] if disease_probs else None
        precautions = get_precautions_tr(prediction_en) if prediction_en else []
        return jsonify(dict(
            diseaseProbs=disease_probs, 
            extractedSymptoms=[_symptom_to_tr(s) for s in state.user_symptoms], 
            prediction=prediction,
            precautions=precautions,
            question=None, 
            done=True, 
            confidence=conf, 
            minConfidence=MIN_INPUT_CONFIDENCE
        ))
    
    state.last_question = next_sym
    tr_q = _symptom_to_tr(next_sym)
    return jsonify(dict(
        diseaseProbs=disease_probs, 
        extractedSymptoms=[_symptom_to_tr(s) for s in state.user_symptoms], 
        prediction=prediction,
        question=f"'{tr_q}' var mı?", 
        done=False, 
        confidence=conf, 
        minConfidence=MIN_INPUT_CONFIDENCE
    ))


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/config")
def config():
    return {
        "MAX_FOLLOWUP_QUESTIONS": MAX_FOLLOWUP_QUESTIONS,
        "MIN_INPUT_CONFIDENCE": MIN_INPUT_CONFIDENCE,
        "CONFIDENCE_THRESHOLD": CONFIDENCE_THRESHOLD,
        "TOP_DISEASES_FOR_QUESTIONS": TOP_DISEASES_FOR_QUESTIONS
    }


if __name__ == "__main__":
    # Run Flask on a non-privileged port to avoid permission issues
    app.run(host="127.0.0.1", port=5000, debug=False)

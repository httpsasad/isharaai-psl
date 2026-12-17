"""Seed catalog for IsharaAI.

50 dynamic signs + 38 Urdu alphabet entries = 88 signs.

NOTE on the alphabet count: the task brief listed 39 characters (it included
both noon (ن) and noon ghunna (ں)) while also specifying 38 alphabet entries
and an 88-sign total. The standard 38-letter Urdu alphabet does not count
noon ghunna as a separate letter, so it is omitted here to keep 50 + 38 = 88.

Descriptions are honest demo placeholders, NOT authoritative PSL instruction.
"""

# (slug, english, urdu_script, roman_urdu, category)
DYNAMIC_SIGNS = [
    # greetings (8)
    ("hello", "Hello", "السلام علیکم", "Assalam-o-Alaikum", "greetings"),
    ("thank-you", "Thank You", "شکریہ", "Shukriya", "greetings"),
    ("please", "Please", "براہ مہربانی", "Baraye Meharbani", "greetings"),
    ("sorry", "Sorry", "معاف کرنا", "Maaf Karna", "greetings"),
    ("yes", "Yes", "ہاں", "Haan", "greetings"),
    ("no", "No", "نہیں", "Nahi", "greetings"),
    ("goodbye", "Goodbye", "خدا حافظ", "Khuda Hafiz", "greetings"),
    ("welcome", "Welcome", "خوش آمدید", "Khush Aamdeed", "greetings"),
    # family (6)
    ("mother", "Mother", "امی", "Ammi", "family"),
    ("father", "Father", "ابو", "Abbu", "family"),
    ("brother", "Brother", "بھائی", "Bhai", "family"),
    ("sister", "Sister", "بہن", "Behan", "family"),
    ("friend", "Friend", "دوست", "Dost", "family"),
    ("baby", "Baby", "بچہ", "Bacha", "family"),
    # food (5)
    ("water", "Water", "پانی", "Pani", "food"),
    ("food", "Food", "کھانا", "Khana", "food"),
    ("tea", "Tea", "چائے", "Chai", "food"),
    ("hungry", "Hungry", "بھوک", "Bhook", "food"),
    ("thirsty", "Thirsty", "پیاس", "Pyaas", "food"),
    # daily (9)
    ("home", "Home", "گھر", "Ghar", "daily"),
    ("school", "School", "اسکول", "School", "daily"),
    ("work", "Work", "کام", "Kaam", "daily"),
    ("money", "Money", "پیسے", "Paisay", "daily"),
    ("phone", "Phone", "فون", "Phone", "daily"),
    ("book", "Book", "کتاب", "Kitab", "daily"),
    ("time", "Time", "وقت", "Waqt", "daily"),
    ("today", "Today", "آج", "Aaj", "daily"),
    ("tomorrow", "Tomorrow", "کل", "Kal", "daily"),
    # feelings (7)
    ("happy", "Happy", "خوش", "Khush", "feelings"),
    ("sad", "Sad", "اداس", "Udaas", "feelings"),
    ("pain", "Pain", "درد", "Dard", "feelings"),
    ("sick", "Sick", "بیمار", "Bimar", "feelings"),
    ("tired", "Tired", "تھکا ہوا", "Thaka Hua", "feelings"),
    ("good", "Good", "اچھا", "Acha", "feelings"),
    ("bad", "Bad", "برا", "Bura", "feelings"),
    # emergency (7)
    ("help", "Help", "مدد", "Madad", "emergency"),
    ("hospital", "Hospital", "ہسپتال", "Hospital", "emergency"),
    ("doctor", "Doctor", "ڈاکٹر", "Doctor", "emergency"),
    ("police", "Police", "پولیس", "Police", "emergency"),
    ("danger", "Danger", "خطرہ", "Khatra", "emergency"),
    ("stop", "Stop", "رکو", "Ruko", "emergency"),
    ("emergency", "Emergency", "ہنگامی", "Hangami", "emergency"),
    # actions (8)
    ("one", "One", "ایک", "Ek", "actions"),
    ("two", "Two", "دو", "Do", "actions"),
    ("three", "Three", "تین", "Teen", "actions"),
    ("come", "Come", "آؤ", "Aao", "actions"),
    ("go", "Go", "جاؤ", "Jao", "actions"),
    ("sit", "Sit", "بیٹھو", "Baitho", "actions"),
    ("stand", "Stand", "کھڑے ہو", "Kharay Ho", "actions"),
    ("wait", "Wait", "انتظار کرو", "Intezar Karo", "actions"),
]

# (slug_suffix, english_name, urdu_character, roman_urdu) — 38 letters
ALPHABET = [
    ("alif", "Alif", "ا", "Alif"),
    ("bay", "Bay", "ب", "Bay"),
    ("pay", "Pay", "پ", "Pay"),
    ("tay", "Tay", "ت", "Tay"),
    ("ttay", "Ṭay", "ٹ", "Ṭay"),
    ("say", "Say", "ث", "Say"),
    ("jeem", "Jeem", "ج", "Jeem"),
    ("chay", "Chay", "چ", "Chay"),
    ("hay", "Hay", "ح", "Hay"),
    ("khay", "Khay", "خ", "Khay"),
    ("dal", "Dal", "د", "Dal"),
    ("ddal", "Ḍal", "ڈ", "Ḍal"),
    ("zal", "Zal", "ذ", "Zal"),
    ("ray", "Ray", "ر", "Ray"),
    ("rray", "Ṛay", "ڑ", "Ṛay"),
    ("zay", "Zay", "ز", "Zay"),
    ("zhay", "Zhay", "ژ", "Zhay"),
    ("seen", "Seen", "س", "Seen"),
    ("sheen", "Sheen", "ش", "Sheen"),
    ("swad", "Swad", "ص", "Swad"),
    ("zwad", "Zwad", "ض", "Zwad"),
    ("toy", "Toy", "ط", "Toy"),
    ("zoy", "Zoy", "ظ", "Zoy"),
    ("ain", "Ain", "ع", "Ain"),
    ("ghain", "Ghain", "غ", "Ghain"),
    ("fay", "Fay", "ف", "Fay"),
    ("qaf", "Qaf", "ق", "Qaf"),
    ("kaf", "Kaf", "ک", "Kaf"),
    ("gaf", "Gaf", "گ", "Gaf"),
    ("lam", "Lam", "ل", "Lam"),
    ("meem", "Meem", "م", "Meem"),
    ("noon", "Noon", "ن", "Noon"),
    ("wao", "Wao", "و", "Wao"),
    ("hay-goal", "Gol Hay", "ہ", "Gol Hay"),
    ("do-chashmi-hay", "Do Chashmi Hay", "ھ", "Do Chashmi Hay"),
    ("hamza", "Hamza", "ء", "Hamza"),
    ("yay", "Yay", "ی", "Yay"),
    ("bari-yay", "Bari Yay", "ے", "Bari Yay"),
]

DEMO_NOTE = "Demo description — verify with PSL instructor."


def build_catalog() -> list[dict]:
    signs: list[dict] = []
    for slug, english, urdu, roman, category in DYNAMIC_SIGNS:
        signs.append(
            {
                "slug": slug,
                "english": english,
                "urdu": urdu,
                "roman_urdu": roman,
                "category": category,
                "description": (
                    f"{DEMO_NOTE} Placeholder entry for the dynamic sign "
                    f"'{english}' ({roman}). No authoritative PSL movement "
                    "instruction is claimed here; confirm the correct form "
                    "with a qualified PSL instructor."
                ),
                "is_dynamic": True,
            }
        )
    for suffix, english, char, roman in ALPHABET:
        signs.append(
            {
                "slug": f"letter-{suffix}",
                "english": english,
                "urdu": char,
                "roman_urdu": roman,
                "category": "alphabet",
                "description": (
                    f"{DEMO_NOTE} Alphabet / fingerspelling entry for the "
                    f"Urdu letter {char} ({english}). Placeholder only; "
                    "confirm the correct handshape with a qualified PSL "
                    "instructor."
                ),
                "is_dynamic": False,
            }
        )
    return signs


DYNAMIC_SLUGS = [s[0] for s in DYNAMIC_SIGNS]  # ordered 50 class labels

EMERGENCY_PHRASES = [
    {
        "english": "I need help",
        "urdu": "مجھے مدد چاہیے",
        "roman_urdu": "Mujhe madad chahiye",
        "sign_slugs": ["help"],
    },
    {
        "english": "Please call a doctor",
        "urdu": "براہ مہربانی ڈاکٹر کو بلائیں",
        "roman_urdu": "Baraye meharbani doctor ko bulayein",
        "sign_slugs": ["please", "doctor", "help"],
    },
    {
        "english": "Take me to the hospital",
        "urdu": "مجھے ہسپتال لے جائیں",
        "roman_urdu": "Mujhe hospital le jayein",
        "sign_slugs": ["hospital", "go"],
    },
    {
        "english": "Call the police",
        "urdu": "پولیس کو بلائیں",
        "roman_urdu": "Police ko bulayein",
        "sign_slugs": ["police", "help"],
    },
    {
        "english": "There is danger, stop",
        "urdu": "خطرہ ہے، رکو",
        "roman_urdu": "Khatra hai, ruko",
        "sign_slugs": ["danger", "stop"],
    },
    {
        "english": "I am sick",
        "urdu": "میں بیمار ہوں",
        "roman_urdu": "Main bimar hoon",
        "sign_slugs": ["sick"],
    },
    {
        "english": "I am in pain",
        "urdu": "مجھے درد ہے",
        "roman_urdu": "Mujhe dard hai",
        "sign_slugs": ["pain"],
    },
    {
        "english": "This is an emergency, please help",
        "urdu": "یہ ہنگامی صورتحال ہے، براہ مہربانی مدد کریں",
        "roman_urdu": "Yeh hangami soorat-e-haal hai, baraye meharbani madad karein",
        "sign_slugs": ["emergency", "please", "help"],
    },
]

assert len(DYNAMIC_SIGNS) == 50, len(DYNAMIC_SIGNS)
assert len(ALPHABET) == 38, len(ALPHABET)
assert len({s["slug"] for s in build_catalog()}) == 88

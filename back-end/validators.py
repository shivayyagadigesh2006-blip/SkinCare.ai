"""
validators.py — Input validation for SkinCare.AI user profiles.
Accepts the field names and values sent by the frontend form.
Returns a sanitized dict with normalised keys for routine.py / recommender.py.
"""

# ── Allowed values (form-matching) ─────────────────────────────────────────

ALLOWED_AGE = ['13-17', '18-24', '25-34', '35-44', '45-54', '55+']

ALLOWED_GENDER = ['Female', 'Male', 'Non-binary', 'Prefer not to say']

ALLOWED_SKIN_TYPE = ['Oily', 'Dry', 'Combination', 'Normal', 'Sensitive']

# Fitzpatrick scale – short codes sent by the form
ALLOWED_FITZPATRICK = ['I', 'II', 'III', 'IV', 'V', 'VI']

# Map short code → full display name used by routine.py / recommender.py
FITZPATRICK_TO_TONE = {
    'I':   'Very fair (Type I)',
    'II':  'Fair (Type II)',
    'III': 'Medium (Type III)',
    'IV':  'Olive (Type IV)',
    'V':   'Brown (Type V)',
    'VI':  'Deep (Type VI)',
}

# Concern values the form's checkboxes emit
ALLOWED_CONCERNS = [
    'Acne', 'Dryness', 'Oiliness', 'Sensitivity',
    'Wrinkles', 'Dark Spots', 'Redness', 'Texture',
]

# Climate options from the form's <select>
ALLOWED_CLIMATE = ['Tropical', 'Desert', 'Temperate', 'Cold', 'Variable']

# Sun-exposure options
ALLOWED_SUN_EXPOSURE = ['Minimal', 'Moderate', 'High']

# Budget options from the form's <select>
ALLOWED_BUDGET = ['Budget', 'Mid-range', 'Premium', 'Luxury']

# Required fields for the form to work
REQUIRED_FIELDS = ['age', 'gender', 'skin_type', 'fitzpatrick', 'budget']


# ── Helpers ────────────────────────────────────────────────────────────────

def _str(value):
    """Strip and return a string; return '' for non-strings or None."""
    if not isinstance(value, str):
        return ''
    return value.strip()


def _resolve_skin_type(data):
    """Accept both 'skin_type' (form) and legacy 'skinType'."""
    return _str(data.get('skin_type') or data.get('skinType', ''))


def _resolve_fitzpatrick(data):
    """Accept both 'fitzpatrick' (form) and legacy 'skinTone'."""
    return _str(data.get('fitzpatrick') or data.get('skinTone', ''))


# ── Main validator ─────────────────────────────────────────────────────────

def validate_profile(data):
    """
    Validate a user-profile dict from the frontend form.

    Returns:
        {
          'valid': bool,
          'errors': { field: message },
          'sanitized': { cleaned & normalised data }
        }
    """
    if not isinstance(data, dict):
        return {
            'valid': False,
            'errors': {'_general': 'Invalid request format. Expected a JSON object.'},
            'sanitized': {},
        }

    errors = {}
    sanitized = {}

    # ── Required-field presence check ──────────────────────────────────────
    for field in REQUIRED_FIELDS:
        # Support legacy field names in the presence check
        actual_key = field
        if field == 'skin_type' and not data.get('skin_type'):
            actual_key = 'skinType'
        if field == 'fitzpatrick' and not data.get('fitzpatrick'):
            actual_key = 'skinTone'

        val = data.get(field) or data.get(actual_key)
        if val is None or (isinstance(val, str) and val.strip() == ''):
            errors[field] = f'{field} is required.'

    # ── Age ────────────────────────────────────────────────────────────────
    age = _str(data.get('age', ''))
    if age and age not in ALLOWED_AGE:
        errors['age'] = f'Invalid age range. Allowed: {", ".join(ALLOWED_AGE)}'
    sanitized['age'] = age

    # ── Gender ─────────────────────────────────────────────────────────────
    gender = _str(data.get('gender', ''))
    if gender and gender not in ALLOWED_GENDER:
        errors['gender'] = f'Invalid gender. Allowed: {", ".join(ALLOWED_GENDER)}'
    sanitized['gender'] = gender

    # ── Skin type  (form sends 'skin_type') ────────────────────────────────
    skin_type = _resolve_skin_type(data)
    if skin_type and skin_type not in ALLOWED_SKIN_TYPE:
        errors['skin_type'] = f'Invalid skin type. Allowed: {", ".join(ALLOWED_SKIN_TYPE)}'
    # Store under both keys so routine.py (which reads 'skinType') still works
    sanitized['skin_type'] = skin_type
    sanitized['skinType'] = skin_type

    # ── Fitzpatrick / skin tone  (form sends short code like 'III') ────────
    fitzpatrick = _resolve_fitzpatrick(data)
    if fitzpatrick and fitzpatrick not in ALLOWED_FITZPATRICK:
        errors['fitzpatrick'] = 'Invalid Fitzpatrick type. Expected I–VI.'
    skin_tone_full = FITZPATRICK_TO_TONE.get(fitzpatrick, fitzpatrick)
    sanitized['fitzpatrick'] = fitzpatrick
    # Provide the full name under 'skinTone' for routine.py
    sanitized['skinTone'] = skin_tone_full

    # ── Concerns  (array from checkboxes, or comma string) ─────────────────
    raw_concerns = data.get('concerns', [])
    if isinstance(raw_concerns, list):
        concern_list = [c.strip() for c in raw_concerns if isinstance(c, str) and c.strip()]
    else:
        concern_list = [c.strip() for c in _str(raw_concerns).split(',') if c.strip()]

    invalid = [c for c in concern_list if c not in ALLOWED_CONCERNS]
    if invalid:
        # Warn but don't block — unknown concerns are just ignored
        print(f'[WARN] Unknown concern(s) skipped: {", ".join(invalid)}')
        concern_list = [c for c in concern_list if c in ALLOWED_CONCERNS]

    concerns_str = ', '.join(concern_list)
    sanitized['concerns'] = concerns_str

    # ── Detected skin concerns from face scan (optional) ────────────────
    raw_detected = data.get('detected_concerns', [])
    if isinstance(raw_detected, list):
        detected_list = [c.strip() for c in raw_detected if isinstance(c, str) and c.strip()]
    else:
        detected_list = [c.strip() for c in _str(raw_detected).split(',') if c.strip()]

    invalid_detected = [c for c in detected_list if c not in ALLOWED_CONCERNS]
    if invalid_detected:
        print(f'[WARN] Unknown detected concern(s) skipped: {", ".join(invalid_detected)}')
        detected_list = [c for c in detected_list if c in ALLOWED_CONCERNS]

    sanitized['detected_concerns'] = detected_list

    # ── Concern requirement ─────────────────────────────────────────────────
    if not concern_list and not detected_list:
        errors['concerns'] = 'Please select at least one primary skin concern or scan your face for automatic detection.'

    # ── Climate ────────────────────────────────────────────────────────────
    climate = _str(data.get('climate', ''))
    if climate and climate not in ALLOWED_CLIMATE:
        # Accept gracefully; just warn
        print(f'[WARN] Unexpected climate value: {climate!r}')
    sanitized['climate'] = climate

    # ── Sun exposure (optional) ────────────────────────────────────────────
    sun_exposure = _str(data.get('sun_exposure', ''))
    sanitized['sun_exposure'] = sun_exposure

    # ── Budget ─────────────────────────────────────────────────────────────
    budget = _str(data.get('budget', ''))
    if budget and budget not in ALLOWED_BUDGET:
        print(f'[WARN] Unexpected budget value: {budget!r}')
    sanitized['budget'] = budget

    # ── Optional free-text fields ──────────────────────────────────────────
    sanitized['ingredients'] = _str(data.get('ingredients', ''))
    sanitized['allergies']   = _str(data.get('allergies',   ''))
    sanitized['medications'] = _str(data.get('medications', ''))
    sanitized['notes']       = _str(data.get('notes',       ''))

    # ── Provide safe defaults for fields routine.py may read ───────────────
    sanitized['water']    = _str(data.get('water',    '2–3L/day'))
    sanitized['diet']     = _str(data.get('diet',     'Balanced / healthy'))
    sanitized['hormonal'] = _str(data.get('hormonal', 'Not applicable'))

    return {
        'valid': len(errors) == 0,
        'errors': errors,
        'sanitized': sanitized,
    }

"""Turns a prompt in another language into English, on this computer.

Uses Meta's NLLB-200 (600M, licence CC BY-NC 4.0: not for commercial use) through onnxruntime, which Fooocus already
needs. It runs on the processor, so it does not take memory from the image model. About 900 MB, downloaded once.
"""
import os
import re

import numpy as np

import modules.config
from modules.studio import StudioError

_URL = 'https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/'
_FILES = {'tokenizer.json': 'tokenizer.json', 'encoder.onnx': 'onnx/encoder_model_quantized.onnx', 'decoder.onnx': 'onnx/decoder_model_quantized.onnx'}
MAX_TOKENS = 200

# name -> (code in the translation model, code for speech in the browser)
LANGUAGES = {
    'Arabic': ('arb_Arab', 'ar-SA'), 'Bengali': ('ben_Beng', 'bn-BD'), 'Bulgarian': ('bul_Cyrl', 'bg-BG'), 'Chinese (simplified)': ('zho_Hans', 'zh-CN'),
    'Chinese (traditional)': ('zho_Hant', 'zh-TW'), 'Croatian': ('hrv_Latn', 'hr-HR'), 'Czech': ('ces_Latn', 'cs-CZ'), 'Danish': ('dan_Latn', 'da-DK'),
    'Dutch': ('nld_Latn', 'nl-NL'), 'English': ('eng_Latn', 'en-US'), 'Filipino': ('tgl_Latn', 'fil-PH'), 'Finnish': ('fin_Latn', 'fi-FI'),
    'French': ('fra_Latn', 'fr-FR'), 'German': ('deu_Latn', 'de-DE'), 'Greek': ('ell_Grek', 'el-GR'), 'Gujarati': ('guj_Gujr', 'gu-IN'),
    'Hebrew': ('heb_Hebr', 'he-IL'), 'Hindi': ('hin_Deva', 'hi-IN'), 'Hungarian': ('hun_Latn', 'hu-HU'), 'Indonesian': ('ind_Latn', 'id-ID'),
    'Italian': ('ita_Latn', 'it-IT'), 'Japanese': ('jpn_Jpan', 'ja-JP'), 'Korean': ('kor_Hang', 'ko-KR'), 'Malay': ('zsm_Latn', 'ms-MY'),
    'Marathi': ('mar_Deva', 'mr-IN'), 'Nepali': ('npi_Deva', 'ne-NP'), 'Norwegian': ('nob_Latn', 'nb-NO'), 'Persian': ('pes_Arab', 'fa-IR'),
    'Polish': ('pol_Latn', 'pl-PL'), 'Portuguese': ('por_Latn', 'pt-BR'), 'Punjabi': ('pan_Guru', 'pa-IN'), 'Romanian': ('ron_Latn', 'ro-RO'),
    'Russian': ('rus_Cyrl', 'ru-RU'), 'Serbian': ('srp_Cyrl', 'sr-RS'), 'Slovak': ('slk_Latn', 'sk-SK'), 'Spanish': ('spa_Latn', 'es-ES'),
    'Swahili': ('swh_Latn', 'sw-KE'), 'Swedish': ('swe_Latn', 'sv-SE'), 'Tamil': ('tam_Taml', 'ta-IN'), 'Telugu': ('tel_Telu', 'te-IN'),
    'Thai': ('tha_Thai', 'th-TH'), 'Turkish': ('tur_Latn', 'tr-TR'), 'Ukrainian': ('ukr_Cyrl', 'uk-UA'), 'Urdu': ('urd_Arab', 'ur-PK'),
    'Vietnamese': ('vie_Latn', 'vi-VN'),
}


def _load(progress=None):
    import onnxruntime
    from tokenizers import Tokenizer
    from modules.model_links import download
    folder = os.path.join(os.path.dirname(modules.config.path_vae_approx), 'translate')
    for name, remote in _FILES.items():
        if not os.path.exists(os.path.join(folder, name)):
            download(_URL + remote, os.path.join(folder, name), progress=progress)
    start = lambda name: onnxruntime.InferenceSession(os.path.join(folder, name), providers=['CPUExecutionProvider'])
    return Tokenizer.from_file(os.path.join(folder, 'tokenizer.json')), start('encoder.onnx'), start('decoder.onnx')


def _translate(text: str, language: str, models) -> str:
    tokenizer, encoder, decoder = models
    code = lambda name: tokenizer.token_to_id(LANGUAGES[name][0])
    end = tokenizer.token_to_id('</s>')
    ids = np.array([[code(language)] + tokenizer.encode(text, add_special_tokens=False).ids[:MAX_TOKENS] + [end]], dtype=np.int64)
    mask = np.ones_like(ids)
    states = encoder.run(None, {'input_ids': ids, 'attention_mask': mask})[0]
    words = [end, code('English')]
    # ponytail: works the whole sentence out again for every word, fine for prompts; use the cached decoder for long texts
    for _ in range(min(MAX_TOKENS, 3 * ids.shape[1] + 10)):
        scores = decoder.run(['logits'], {'input_ids': np.array([words], dtype=np.int64), 'encoder_attention_mask': mask, 'encoder_hidden_states': states})[0]
        words.append(int(scores[0, -1].argmax()))
        if words[-1] == end:
            break
    return tokenizer.decode(words[2:], skip_special_tokens=True).strip()


def to_english(text: str | None, language: str | None, progress=None, load=_load) -> str:
    """Translates a prompt. Keeps @names, the {a|b} choices of the prompt mixer and line breaks."""
    text = (text or '').strip()
    if not text:
        raise StudioError('Type or speak a prompt first.')
    if language not in LANGUAGES:
        raise StudioError('Choose your language first.')
    if language == 'English':
        return text
    models = load(progress)
    names = re.findall(r'(?<!\w)@\w+', text)
    parts = []
    for part in re.split(r'([{}|\n])', re.sub(r'(?<!\w)@(?=\w)', '', text)):
        if any(x.isalpha() for x in part):
            space = part[:len(part) - len(part.lstrip())], part[len(part.rstrip()):]
            translated = _translate(part.strip(), language, models)
            if not re.search(r'[.!?。！？।]\s*$', part):
                translated = translated.rstrip('.')
            part = space[0] + translated + space[1]
        parts.append(part)
    result = ''.join(parts)
    for name in dict.fromkeys(names):
        found = re.search(rf'(?<![\w@]){re.escape(name[1:])}(?!\w)', result, re.IGNORECASE)
        result = result[:found.start()] + name + result[found.end():] if found else f'{result}, {name}'
    return result
